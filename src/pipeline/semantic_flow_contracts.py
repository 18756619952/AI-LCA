from __future__ import annotations

import copy
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

TRANSPORT_SERVICE_UNITS = {
    "ton kilometer", "ton-kilometer", "ton kilometre", "ton-kilometre",
    "ton*kilometer", "ton*kilometre", "ton km", "t km", "t*km", "t-km",
    "tkm", "metric ton kilometer", "metric ton-kilometer",
    "kg kilometer", "kg-kilometer", "kg kilometre", "kg-kilometre",
    "kg km", "kg*km", "kg-km", "kgkm",
}

MASS_UNITS = {
    "kg", "kilogram", "kilograms",
    "g", "gram", "grams",
    "mg", "milligram", "milligrams",
    "t", "ton", "tons", "tonne", "tonnes", "metric ton", "metric tons",
}

VOLUME_UNITS = {
    "l", "liter", "liters", "litre", "litres",
    "ml", "milliliter", "milliliters", "millilitre", "millilitres",
    "m3", "m^3", "cubic meter", "cubic metre", "cubic meters", "cubic metres",
}

ENERGY_UNITS = {"j", "kj", "mj", "gj", "wh", "kwh", "mwh"}

FUEL_TOKENS = {
    "diesel", "coal", "fuel", "gasoline", "petrol", "kerosene", "fuel oil",
    "heavy fuel oil", "light fuel oil", "natural gas", "lng", "lpg", "coke",
    "coke breeze", "coke oven gas", "anthracite", "petroleum coke", "biogas",
    "biofuel", "biodiesel", "charcoal",
}

TRANSPORT_CONTEXT_TOKENS = {
    "transport", "transportation", "freight", "rail", "railway", "train",
    "truck", "lorry", "ship", "shipping", "road", "haulage", "vehicle",
}

SERVICE_PROVIDER_TOKENS = {
    "transport, freight", "freight train", "lorry", "truck", "ton kilometer",
    "ton-kilometer", "tkm", "rail freight", "market for transport",
}

# Class-level query redirects. These are not row-specific patches: they are fuel-family
# aliases used only when a transport-context record is measured as mass/volume/energy.
FUEL_ALIAS_PROFILES = {
    "diesel": [
        "market for diesel", "diesel", "diesel, low-sulfur", "diesel production",
    ],
    "hard_coal": [
        "market for hard coal", "hard coal", "market for coal", "coal production",
    ],
    "coal": [
        "market for hard coal", "market for coal", "hard coal", "coal production",
    ],
    "gasoline": [
        "market for petrol", "market for gasoline", "petrol", "gasoline production",
    ],
    "kerosene": [
        "market for kerosene", "kerosene", "kerosene production",
    ],
    "fuel_oil": [
        "market for fuel oil", "fuel oil", "heavy fuel oil", "light fuel oil",
    ],
    "natural_gas": [
        "market for natural gas", "natural gas", "natural gas, high pressure",
    ],
}


def _norm(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip().lower()
    s = s.replace("_", " ").replace("·", "*")
    s = re.sub(r"\s+", " ", s)
    return s


def norm_unit(x: Any) -> str:
    s = _norm(x)
    s = s.replace("kilometre", "kilometer")
    s = s.replace("tonne", "ton")
    s = s.replace("tonnes", "tons")
    s = s.replace("litre", "liter")
    s = s.replace("litres", "liters")
    return re.sub(r"\s+", " ", s).strip()


def unit_dimension(unit: Any) -> str:
    u = norm_unit(unit)
    if not u:
        return "unknown"
    if u in TRANSPORT_SERVICE_UNITS:
        return "transport_service"
    if u in MASS_UNITS:
        return "mass"
    if u in VOLUME_UNITS:
        return "volume"
    if u in ENERGY_UNITS:
        return "energy"
    if "ton kilometer" in u or "ton-kilometer" in u or "tkm" in u:
        return "transport_service"
    if re.search(r"\bt\s*[\-* ]\s*km\b", u):
        return "transport_service"
    return "unknown"


def has_any(text: str, tokens: set[str]) -> bool:
    t = _norm(text)
    return any(tok in t for tok in tokens)


def get_arg(argv: list[str], flag: str) -> str | None:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def replace_arg(argv: list[str], flag: str, new_value: str) -> list[str]:
    out = list(argv)
    for i, a in enumerate(out):
        if a == flag and i + 1 < len(out):
            out[i + 1] = new_value
            return out
        if a.startswith(flag + "="):
            out[i] = flag + "=" + new_value
            return out
    out.extend([flag, new_value])
    return out


def load_json(path: str | Path | None) -> Any:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(path: str | Path, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def iter_dicts(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from iter_dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_dicts(v)


def collect_record_dicts(obj: Any, parent_key: str | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def rec(x: Any, pk: str | None = None):
        if isinstance(x, dict):
            looks_like_record = any(k in x for k in ("record_id", "row_id", "source_record_id"))
            if not looks_like_record and pk and re.match(r"^row[_-]?\d+", str(pk)):
                if any(k in x for k in ("flow", "name", "flow_name", "original_name", "unit", "amount", "mapping_status", "decision")):
                    x.setdefault("record_id", str(pk))
                    looks_like_record = True
            if looks_like_record:
                out.append(x)
            for k, v in x.items():
                rec(v, str(k))
        elif isinstance(x, list):
            for v in x:
                rec(v, pk)

    rec(obj, parent_key)
    seen = set()
    deduped = []
    for d in out:
        ident = id(d)
        if ident not in seen:
            seen.add(ident)
            deduped.append(d)
    return deduped


def record_id(r: dict[str, Any]) -> str:
    for k in ("record_id", "row_id", "source_record_id", "id"):
        v = r.get(k)
        if v and re.match(r"^row[_-]?\d+", str(v)):
            return str(v)
    for k in ("record_id", "row_id", "source_record_id"):
        if r.get(k):
            return str(r[k])
    return ""


def text_value(r: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        v = r.get(k)
        if v not in (None, ""):
            return str(v)
    return ""


def record_name(r: dict[str, Any], fallback: dict[str, Any] | None = None) -> str:
    keys = ("flow", "name", "flow_name", "original_name", "input_name", "source_name")
    v = text_value(r, keys)
    if v:
        return v
    if fallback:
        return text_value(fallback, keys)
    return ""


def source_unit(r: dict[str, Any], fallback: dict[str, Any] | None = None) -> str:
    keys = ("source_unit", "input_unit", "lci_unit", "original_unit", "from_unit", "unit")
    v = text_value(r, keys)
    if v:
        return v
    if fallback:
        return text_value(fallback, keys)
    return ""


def provider_unit(obj: dict[str, Any]) -> str:
    for key in ("selected_provider", "selected_candidate", "provider", "activity", "dataset", "chosen_candidate"):
        v = obj.get(key)
        if isinstance(v, dict):
            for uk in ("selected_provider_unit", "provider_unit", "reference_unit", "unit"):
                if v.get(uk):
                    return str(v[uk])
    for uk in ("selected_provider_unit", "provider_unit", "reference_unit"):
        if obj.get(uk):
            return str(obj[uk])
    if any(k in obj for k in ("activity_name", "dataset_name", "provider_name", "reference_product", "code", "database")):
        if obj.get("unit"):
            return str(obj["unit"])
    return ""


def provider_name(obj: dict[str, Any]) -> str:
    vals: list[str] = []
    for key in ("selected_provider", "selected_candidate", "provider", "activity", "dataset", "chosen_candidate"):
        v = obj.get(key)
        if isinstance(v, dict):
            for nk in ("name", "activity_name", "dataset_name", "provider_name", "reference_product"):
                if v.get(nk):
                    vals.append(str(v[nk]))
    for nk in ("selected_provider_name", "provider_name", "activity_name", "dataset_name", "name", "reference_product"):
        if obj.get(nk):
            vals.append(str(obj[nk]))
    return " | ".join(dict.fromkeys(vals))


def bundle_lookup(bundle: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if bundle is None:
        return out
    for d in collect_record_dicts(bundle):
        rid = record_id(d)
        if rid and rid not in out:
            out[rid] = d
    return out


def policy_lookup(policy: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if policy is None:
        return out
    for d in collect_record_dicts(policy):
        rid = record_id(d)
        if rid and rid not in out:
            out[rid] = d
    return out


def existing_semantic_class(r: dict[str, Any], fallback: dict[str, Any] | None = None) -> str:
    keys = ("semantic_class", "class", "flow_semantic_class", "mapping_semantic_class")
    v = text_value(r, keys)
    if v:
        return v
    if fallback:
        return text_value(fallback, keys)
    return ""


def classify_flow_contract(flow_name: str, unit: str, current_class: str = "") -> dict[str, Any]:
    name = _norm(flow_name)
    cls = _norm(current_class)
    dim = unit_dimension(unit)
    transport_context = has_any(name, TRANSPORT_CONTEXT_TOKENS) or "freight_transport" in cls
    fuel_like = has_any(name, FUEL_TOKENS)

    result_class = current_class or "generic_technosphere_input"
    reason = "no_refinement"

    if transport_context and fuel_like and dim in {"mass", "volume", "energy"}:
        result_class = "transport_fuel_inventory"
        reason = "transport_context_plus_fuel_token_plus_non_service_unit"
    elif "freight_transport" in cls and dim in {"mass", "volume", "energy"}:
        result_class = "transport_context_material_or_fuel_inventory"
        reason = "freight_transport_class_with_non_service_unit"
    elif transport_context and dim == "transport_service":
        result_class = "freight_transport_service"
        reason = "transport_context_plus_transport_service_unit"

    contract: dict[str, Any] = {
        "source_unit_dimension": dim,
        "classification_reason": reason,
    }

    if result_class in {"transport_fuel_inventory", "transport_context_material_or_fuel_inventory"}:
        contract.update({
            "contract_type": "provider_unit_dimension_contract",
            "allowed_provider_dimensions": ["mass", "volume", "energy", "unknown"],
            "disallowed_provider_dimensions": ["transport_service"],
            "disallowed_provider_units": sorted(TRANSPORT_SERVICE_UNITS),
            "hard_veto_reason": (
                "A fuel/material inventory given in mass, volume, or energy units must not be mapped "
                "to a freight transport service provider measured in ton-kilometer."
            ),
            "query_redirect_policy": "fuel_or_energy_carrier_supply_not_transport_service",
        })
    elif result_class == "freight_transport_service":
        contract.update({
            "contract_type": "provider_unit_dimension_contract",
            "allowed_provider_dimensions": ["transport_service"],
            "disallowed_provider_dimensions": ["mass", "volume", "energy"],
            "query_redirect_policy": "transport_service_activity",
        })

    return {"semantic_class": result_class, "semantic_contract": contract}


def fuel_aliases_for_name(flow_name: str) -> list[str]:
    t = _norm(flow_name)
    aliases: list[str] = []
    if "diesel" in t:
        aliases += FUEL_ALIAS_PROFILES["diesel"]
    if "coal" in t:
        if "hard coal" in t or "rail" in t or "railway" in t or "train" in t:
            aliases += FUEL_ALIAS_PROFILES["hard_coal"]
        else:
            aliases += FUEL_ALIAS_PROFILES["coal"]
    if "gasoline" in t or "petrol" in t:
        aliases += FUEL_ALIAS_PROFILES["gasoline"]
    if "kerosene" in t:
        aliases += FUEL_ALIAS_PROFILES["kerosene"]
    if "fuel oil" in t:
        aliases += FUEL_ALIAS_PROFILES["fuel_oil"]
    if "natural gas" in t:
        aliases += FUEL_ALIAS_PROFILES["natural_gas"]

    if not aliases:
        stripped = t
        for tok in sorted(TRANSPORT_CONTEXT_TOKENS, key=len, reverse=True):
            stripped = stripped.replace(tok, " ")
        stripped = re.sub(r"\b(for|by|of|in|to|from)\b", " ", stripped)
        stripped = re.sub(r"\s+", " ", stripped).strip(" ,;:-")
        if stripped:
            aliases += [f"market for {stripped}", stripped]

    deduped: list[str] = []
    for a in aliases:
        a = re.sub(r"\s+", " ", a).strip()
        if a and a not in deduped:
            deduped.append(a)
    return deduped


def merge_contract_into_record(r: dict[str, Any], bundle_rec: dict[str, Any] | None = None, policy_rec: dict[str, Any] | None = None) -> bool:
    name = record_name(r, bundle_rec or policy_rec)
    unit = source_unit(r, bundle_rec or policy_rec)
    current = existing_semantic_class(r, policy_rec or bundle_rec)
    info = classify_flow_contract(name, unit, current)
    new_class = info["semantic_class"]
    contract = info["semantic_contract"]
    changed = False

    merged_record: dict[str, Any] = {}
    for obj in (r, policy_rec, bundle_rec):
        if isinstance(obj, dict):
            merged_record.update(obj)
    try:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from src.core.semantic_taxonomy import classify_record, taxonomy_state_dict
        from src.mapping.provider_family_contracts import (
            build_contract_aligned_hint_profile,
            build_provider_family_contract,
        )

        state = taxonomy_state_dict(classify_record(merged_record))
        taxonomy_class = state.get("semantic_category")
        if taxonomy_class and taxonomy_class not in {"unknown", "none", "generic_technosphere_input"}:
            new_class = str(taxonomy_class)
        if r.get("semantic_taxonomy_state") != state:
            r["semantic_taxonomy_state"] = state
            changed = True

        if bool(state.get("requires_provider")):
            provider_contract = build_provider_family_contract(merged_record, {"semantic_class": new_class})
        else:
            provider_contract = {}
        if r.get("provider_family_contract") != provider_contract:
            r["provider_family_contract"] = provider_contract
            changed = True
        hint_profile = (
            build_contract_aligned_hint_profile(merged_record, {"semantic_class": new_class})
            if bool(state.get("requires_provider"))
            else {
                "contract_alignment_status": "provider_not_required_by_semantic_taxonomy",
                "contract_alignment_reason": state.get("role_reason"),
                "alignment_notes": ["Provider family contract skipped because this row is not a provider-mapped exchange."],
            }
        )
        original_hint_snapshot = {
            "semantic_class": r.get("semantic_class"),
            "preferred_query_terms": copy.deepcopy(r.get("preferred_query_terms")),
            "preferred_reference_terms": copy.deepcopy(r.get("preferred_reference_terms")),
            "forbidden_terms": copy.deepcopy(r.get("forbidden_terms")),
            "proxy_family": r.get("proxy_family"),
            "target_semantic_family": r.get("target_semantic_family"),
        }
        for key in [
            "target_semantic_family",
            "expected_provider_type",
            "preferred_query_terms",
            "preferred_reference_terms",
            "forbidden_terms",
            "proxy_allowed",
            "proxy_family",
            "fallback_provider_strategy",
            "category_contract",
            "required_identity_terms",
            "forbidden_identity_terms",
            "proxy_risk",
            "requires_user_review_later",
        ]:
            if key in hint_profile and r.get(key) != hint_profile.get(key):
                r[key] = copy.deepcopy(hint_profile.get(key))
                changed = True
        r["contract_alignment_status"] = hint_profile.get("contract_alignment_status")
        r["contract_alignment_reason"] = hint_profile.get("contract_alignment_reason")
        r["contract_aligned_policy_source"] = "semantic_flow_contracts.merge_contract_into_record"
        if "contract_alignment_original_policy" not in r:
            r["contract_alignment_original_policy"] = original_hint_snapshot
            changed = True
        alignment_notes = list(r.get("contract_alignment_notes") or []) if isinstance(r.get("contract_alignment_notes"), list) else []
        for note in hint_profile.get("alignment_notes") or []:
            if note not in alignment_notes:
                alignment_notes.append(note)
        if alignment_notes != r.get("contract_alignment_notes"):
            r["contract_alignment_notes"] = alignment_notes
            changed = True

        route_class = state.get("route_class")
        provider_family = provider_contract.get("flow_family") if bool(state.get("requires_provider")) else None
        route_audit = {
            "schema_version": "route_provider_audit_v1",
            "route_class": route_class,
            "provider_family": provider_family,
            "semantic_category": state.get("semantic_category"),
            "fallback_status": state.get("fallback_status"),
            "requires_provider": state.get("requires_provider"),
            "requires_calculation": state.get("requires_calculation"),
            "mapping_eligible": state.get("mapping_eligible"),
            "reason": state.get("role_reason"),
        }
        if r.get("route_class") != route_class:
            r["route_class"] = route_class
            changed = True
        if r.get("provider_family") != provider_family:
            r["provider_family"] = provider_family
            changed = True
        if r.get("route_provider_audit") != route_audit:
            r["route_provider_audit"] = route_audit
            changed = True

        if state.get("mapping_eligible") is not None:
            desired = bool(state.get("mapping_eligible"))
            if r.get("include_in_mapping") != desired:
                r["include_in_mapping"] = desired
                changed = True
        if state.get("requires_calculation") is not None:
            desired = bool(state.get("requires_calculation"))
            if r.get("include_in_calculation") != desired:
                r["include_in_calculation"] = desired
                changed = True
    except Exception:
        pass

    if contract.get("contract_type"):
        old = r.get("semantic_class")
        if old and old != new_class and "semantic_class_original" not in r:
            r["semantic_class_original"] = old
        if new_class and r.get("semantic_class") != new_class:
            r["semantic_class"] = new_class
            changed = True
        if r.get("semantic_contract") != contract:
            r["semantic_contract"] = contract
            changed = True
    elif new_class and r.get("semantic_class") != new_class:
        old = r.get("semantic_class")
        if old and old != new_class and "semantic_class_original" not in r:
            r["semantic_class_original"] = old
        r["semantic_class"] = new_class
        changed = True
    return changed


def recompute_semantic_class_counts(policy: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in collect_record_dicts(policy):
        cls = r.get("semantic_class")
        if isinstance(cls, str) and cls:
            counts[cls] = counts.get(cls, 0) + 1
    if isinstance(policy, dict):
        if counts:
            policy["semantic_class_counts"] = counts
        summary = policy.get("summary")
        if isinstance(summary, dict) and counts:
            summary["semantic_class_counts"] = counts
    return counts


def refine_policy(policy: Any, bundle: Any = None) -> tuple[Any, dict[str, Any]]:
    b = bundle_lookup(bundle)
    changed_records = []
    for r in collect_record_dicts(policy):
        rid = record_id(r)
        if merge_contract_into_record(r, b.get(rid)):
            changed_records.append({
                "record_id": rid,
                "flow": record_name(r, b.get(rid)),
                "unit": source_unit(r, b.get(rid)),
                "semantic_class": r.get("semantic_class"),
                "semantic_contract": r.get("semantic_contract"),
            })
    counts = recompute_semantic_class_counts(policy)
    return policy, {
        "schema_version": "semantic_flow_contract_refinement_v2",
        "changed_count": len(changed_records),
        "changed_records": changed_records,
        "semantic_class_counts": counts,
    }


def redirect_transport_fuel_records_in_bundle(bundle: Any) -> tuple[Any, dict[str, Any]]:
    changed = []
    for r in collect_record_dicts(bundle):
        rid = record_id(r)
        name = record_name(r)
        unit = source_unit(r)
        info = classify_flow_contract(name, unit, existing_semantic_class(r))
        if info["semantic_class"] != "transport_fuel_inventory":
            continue
        aliases = fuel_aliases_for_name(name)
        if not aliases:
            continue
        primary = aliases[0]
        if "semantic_query_redirect_original" not in r:
            r["semantic_query_redirect_original"] = {
                "flow": r.get("flow"),
                "name": r.get("name"),
                "flow_name": r.get("flow_name"),
                "input_name": r.get("input_name"),
                "original_name": r.get("original_name"),
            }
        # Preserve original_name if present; change active search-facing fields only.
        wrote = False
        for key in ("flow", "name", "flow_name", "input_name", "source_name"):
            if key in r:
                r[key] = primary
                wrote = True
        if not wrote:
            r["flow_name"] = primary
        r["semantic_class"] = "transport_fuel_inventory"
        r["semantic_contract"] = info["semantic_contract"]
        r["semantic_query_redirect"] = {
            "policy": "transport_fuel_inventory_query_redirect_v2",
            "original_flow_name": name,
            "source_unit": unit,
            "primary_query": primary,
            "query_aliases": aliases,
            "provider_unit_constraint": "mass_or_volume_or_energy_not_transport_service",
            "blocked_provider_units": sorted(TRANSPORT_SERVICE_UNITS),
        }
        # Add likely field names used by retrievers/LLM expansion modules without assuming one exact schema.
        existing_aliases = []
        for key in ("query_aliases", "search_aliases", "candidate_search_names", "llm_query_expansion_terms"):
            if isinstance(r.get(key), list):
                existing_aliases.extend(str(x) for x in r[key])
        merged_aliases = []
        for x in aliases + existing_aliases:
            if x and x not in merged_aliases:
                merged_aliases.append(x)
        r["query_aliases"] = merged_aliases
        r["search_aliases"] = merged_aliases
        r["candidate_search_names"] = merged_aliases
        changed.append({
            "record_id": rid,
            "original_flow": name,
            "source_unit": unit,
            "semantic_class": "transport_fuel_inventory",
            "primary_query": primary,
            "query_aliases": aliases,
        })
    return bundle, {
        "schema_version": "semantic_query_redirect_v2",
        "redirected_count": len(changed),
        "redirected_records": changed,
    }


def candidate_lists(r: dict[str, Any]) -> list[list[dict[str, Any]]]:
    lists: list[list[dict[str, Any]]] = []
    for d in iter_dicts(r):
        for _k, v in d.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                sample = v[0]
                if any(key in sample for key in ("unit", "reference_unit", "activity_name", "dataset_name", "provider_name", "name", "reference_product")):
                    lists.append(v)
    seen = set()
    out = []
    for lst in lists:
        ident = id(lst)
        if ident not in seen:
            seen.add(ident)
            out.append(lst)
    return out


def contract_violation_for_provider(r: dict[str, Any], provider_obj: dict[str, Any] | None = None) -> dict[str, Any] | None:
    contract = r.get("semantic_contract")
    if not isinstance(contract, dict) or not contract.get("contract_type"):
        return None
    obj = provider_obj or r
    pu = provider_unit(obj)
    pn = provider_name(obj)
    pdim = unit_dimension(pu)
    disallowed_dims = set(contract.get("disallowed_provider_dimensions") or [])
    allowed_dims = set(contract.get("allowed_provider_dimensions") or [])
    if pdim in disallowed_dims:
        return {
            "violation_type": "provider_unit_dimension_contract_violation",
            "provider_name": pn,
            "provider_unit": pu,
            "provider_dimension": pdim,
            "disallowed_provider_dimensions": sorted(disallowed_dims),
            "reason": contract.get("hard_veto_reason") or "Provider unit dimension violates semantic contract.",
        }
    if r.get("semantic_class") == "transport_fuel_inventory":
        if pdim == "transport_service" or has_any(pn, SERVICE_PROVIDER_TOKENS):
            return {
                "violation_type": "transport_fuel_mapped_to_transport_service",
                "provider_name": pn,
                "provider_unit": pu,
                "provider_dimension": pdim,
                "reason": "Transport fuel inventory cannot use freight transport-service provider.",
            }
    if allowed_dims and pdim != "unknown" and pdim not in allowed_dims:
        return {
            "violation_type": "provider_unit_dimension_not_allowed",
            "provider_name": pn,
            "provider_unit": pu,
            "provider_dimension": pdim,
            "allowed_provider_dimensions": sorted(allowed_dims),
            "reason": "Provider unit dimension is not in allowed semantic contract dimensions.",
        }
    return None


def candidate_score_for_contract(r: dict[str, Any], cand: dict[str, Any]) -> int:
    score = 0
    pu = provider_unit(cand)
    pn = _norm(provider_name(cand))
    pdim = unit_dimension(pu)
    cls = r.get("semantic_class")
    if cls == "transport_fuel_inventory":
        if pdim in {"mass", "volume", "energy"}:
            score += 100
        if has_any(pn, FUEL_TOKENS):
            score += 40
        if "market for" in pn:
            score += 10
        if has_any(pn, SERVICE_PROVIDER_TOKENS):
            score -= 200
    elif cls == "freight_transport_service":
        if pdim == "transport_service":
            score += 100
    return score


def choose_compatible_candidate(r: dict[str, Any]) -> dict[str, Any] | None:
    best = None
    best_score = -10**9
    for lst in candidate_lists(r):
        for cand in lst:
            if contract_violation_for_provider(r, cand):
                cand["semantic_contract_candidate_status"] = "blocked_by_provider_unit_contract"
                continue
            score = candidate_score_for_contract(r, cand)
            cand["semantic_contract_candidate_status"] = "allowed_by_provider_unit_contract"
            cand["semantic_contract_candidate_score"] = score
            if score > best_score:
                best = cand
                best_score = score
    if best is not None and best_score >= 0:
        return copy.deepcopy(best)
    return None


def promote_candidate(r: dict[str, Any], cand: dict[str, Any], violation: dict[str, Any]) -> None:
    for k in ("selected_provider", "selected_candidate", "selected_provider_id", "selected_provider_name", "selected_provider_unit", "selected_index"):
        if k in r and f"contract_blocked_{k}" not in r:
            r[f"contract_blocked_{k}"] = copy.deepcopy(r.get(k))
    r["selected_candidate"] = cand
    r["selected_provider"] = cand
    r["selected_provider_name"] = provider_name(cand)
    r["selected_provider_unit"] = provider_unit(cand)
    cand_id = None
    for k in ("provider_id", "activity_id", "id", "code", "key"):
        if cand.get(k):
            cand_id = cand.get(k)
            break
    if cand_id is not None:
        r["selected_provider_id"] = cand_id
    r["mapping_status"] = "accept"
    r["decision"] = "accept"
    r["review_status"] = "contract_reselected_accept"
    r["semantic_contract_action"] = {
        "action": "reselected_compatible_candidate",
        "blocked_violation": violation,
        "new_provider_name": r.get("selected_provider_name"),
        "new_provider_unit": r.get("selected_provider_unit"),
    }


def block_record(r: dict[str, Any], violation: dict[str, Any]) -> None:
    for k in ("selected_provider", "selected_candidate", "selected_provider_id", "selected_provider_name", "selected_provider_unit", "selected_index"):
        if k in r and f"contract_blocked_{k}" not in r:
            r[f"contract_blocked_{k}"] = copy.deepcopy(r.get(k))
            r[k] = None
    r["mapping_status"] = "escalate"
    r["decision"] = "escalate"
    r["review_status"] = "manual_review_queue"
    r["risk_level"] = "high"
    r["semantic_contract_action"] = {
        "action": "blocked_provider_unit_contract_violation",
        "violation": violation,
        "required_action": "Re-run retrieval/selection with semantic class query redirection and provider-unit dimension constraints.",
    }


def enforce_mapping_contracts(mapping: Any, semantic_policy: Any = None, bundle: Any = None, stage: str = "mapping") -> tuple[Any, dict[str, Any]]:
    b = bundle_lookup(bundle)
    p = policy_lookup(semantic_policy)
    report = {
        "schema_version": "semantic_mapping_contract_enforcement_v2",
        "stage": stage,
        "records_seen": 0,
        "contract_records": 0,
        "violations": 0,
        "reselected": 0,
        "blocked": 0,
        "changed_records": [],
    }
    for r in collect_record_dicts(mapping):
        rid = record_id(r)
        if not rid:
            continue
        report["records_seen"] += 1
        policy_rec = p.get(rid)
        bundle_rec = b.get(rid)
        if policy_rec and isinstance(policy_rec.get("semantic_contract"), dict):
            if "semantic_class" in policy_rec:
                r.setdefault("semantic_class_original", r.get("semantic_class"))
                r["semantic_class"] = policy_rec.get("semantic_class")
            r["semantic_contract"] = copy.deepcopy(policy_rec.get("semantic_contract"))
        else:
            merge_contract_into_record(r, bundle_rec, policy_rec)
        if isinstance(r.get("semantic_contract"), dict) and r["semantic_contract"].get("contract_type"):
            report["contract_records"] += 1
            for lst in candidate_lists(r):
                for cand in lst:
                    if contract_violation_for_provider(r, cand):
                        cand["semantic_contract_candidate_status"] = "blocked_by_provider_unit_contract"
                    else:
                        cand["semantic_contract_candidate_status"] = "allowed_by_provider_unit_contract"
        violation = contract_violation_for_provider(r)
        if not violation:
            continue
        report["violations"] += 1
        compatible = choose_compatible_candidate(r)
        if compatible is not None:
            promote_candidate(r, compatible, violation)
            action = "reselected"
            report["reselected"] += 1
        else:
            block_record(r, violation)
            action = "blocked"
            report["blocked"] += 1
        report["changed_records"].append({
            "record_id": rid,
            "flow": record_name(r, bundle_rec or policy_rec),
            "source_unit": source_unit(r, bundle_rec or policy_rec),
            "semantic_class": r.get("semantic_class"),
            "action": action,
            "violation": violation,
            "selected_provider_name": r.get("selected_provider_name"),
            "selected_provider_unit": r.get("selected_provider_unit"),
        })
    return mapping, report


def preprocess_cli_inputs(kind: str, argv: list[str]) -> tuple[list[str], dict[str, Any] | None]:
    if kind != "retrieval_mapping":
        return list(argv), None
    bundle_path = get_arg(argv, "--bundle")
    output_path = get_arg(argv, "--output")
    if not bundle_path:
        return list(argv), None
    bundle = load_json(bundle_path)
    if bundle is None:
        return list(argv), None
    redirected, report = redirect_transport_fuel_records_in_bundle(bundle)
    if report.get("redirected_count", 0) <= 0:
        return list(argv), report
    src = Path(bundle_path)
    out_base = Path(output_path) if output_path else src
    temp_bundle = out_base.with_suffix(out_base.suffix + f".semantic_query_redirect_{os.getpid()}.json")
    write_json(temp_bundle, redirected)
    new_argv = replace_arg(argv, "--bundle", str(temp_bundle))
    report["original_bundle"] = str(src)
    report["redirected_bundle"] = str(temp_bundle)
    if output_path:
        write_json(str(output_path) + ".semantic_query_redirect_report.json", report)
    return new_argv, report


def postprocess_cli_outputs(kind: str, argv: list[str]) -> dict[str, Any] | None:
    if kind == "policy":
        output = get_arg(argv, "--output")
        bundle_path = get_arg(argv, "--bundle")
        if not output:
            return None
        policy = load_json(output)
        bundle = load_json(bundle_path)
        if policy is None:
            return None
        refined, report = refine_policy(policy, bundle)
        write_json(output, refined)
        report_path = str(output) + ".semantic_contract_report.json"
        report["output"] = str(output)
        write_json(report_path, report)
        return report
    if kind in {"mapping", "retrieval_mapping"}:
        output = get_arg(argv, "--output") or get_arg(argv, "--output-mapping")
        semantic_policy_path = get_arg(argv, "--semantic-mapping-policy")
        bundle_path = get_arg(argv, "--bundle") or get_arg(argv, "--input-bundle")
        if not output:
            return None
        mapping = load_json(output)
        policy = load_json(semantic_policy_path)
        bundle = load_json(bundle_path)
        if mapping is None:
            return None
        enforced, report = enforce_mapping_contracts(mapping, policy, bundle, stage="wrapped_cli:" + kind)
        write_json(output, enforced)
        report_path = str(output) + ".semantic_contract_enforcement_report.json"
        report["output"] = str(output)
        write_json(report_path, report)
        return report
    return None

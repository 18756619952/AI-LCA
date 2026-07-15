from __future__ import annotations

import argparse
import csv
import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.normalization.unit_bridge_registry import find_unit_bridge, load_unit_bridge_profiles

# N54B_TRANSPORT_UNIT_ALIASES_V1


MILE_TO_KM = 1.60934
KG_PER_TONNE = 1000.0


def _read_json(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        out = float(text)
        return out if math.isfinite(out) else None
    except Exception:
        return None


def _norm_space(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _canonical_text(value: Any) -> str:
    """
    Canonical text key for graph matching.

    Important:
    - kg Feedstock and kg feedstock must be identical.
    - whitespace differences must not break normalization.
    """
    return _norm_space(value).lower()


def _display_text(value: Any) -> str:
    return _norm_space(value)


def _unit_alias(unit: Any) -> str:
    low = _canonical_text(unit)

    aliases = {
        "kg": "kg",
        "kilogram": "kg",
        "kilograms": "kg",
        "g": "g",
        "gram": "g",
        "grams": "g",
        "mj": "MJ",
        "megajoule": "MJ",
        "megajoules": "MJ",
        "kwh": "kWh",
        "kw h": "kWh",
        "kilowatt-hour": "kWh",
        "kilowatt hour": "kWh",
        "kilowatt-hours": "kWh",
        "kilowatt hours": "kWh",
        "mile": "miles",
        "miles": "miles",
        "mi": "miles",
        "km": "km",
        "kilometer": "km",
        "kilometers": "km",
        "kilometre": "km",
        "kilometres": "km",
        "t*km": "ton kilometer",
        "tkm": "ton kilometer",
        "t-km": "ton kilometer",
        "t km": "ton kilometer",
        "ton-km": "ton kilometer",
        "ton km": "ton kilometer",
        "ton kilometer": "ton kilometer",
        "ton kilometers": "ton kilometer",
        "ton kilometre": "ton kilometer",
        "ton kilometres": "ton kilometer",
        "ton-kilometer": "ton kilometer",
        "ton-kilometers": "ton kilometer",
        "ton-kilometre": "ton kilometer",
        "ton-kilometres": "ton kilometer",
        "tonne-km": "ton kilometer",
        "tonne km": "ton kilometer",
        "tonne kilometer": "ton kilometer",
        "tonne kilometers": "ton kilometer",
        "tonne kilometre": "ton kilometer",
        "tonne kilometres": "ton kilometer",
        "tonne-kilometer": "ton kilometer",
        "tonne-kilometers": "ton kilometer",
        "tonne-kilometre": "ton kilometer",
        "tonne-kilometres": "ton kilometer",
        "kg mile": "kg mile",
        "kg miles": "kg mile",
        "kg*mi": "kg mile",
        "kg-mi": "kg mile",
        "kg mi": "kg mile",
        "kg kilometer": "kg kilometer",
        "kg kilometers": "kg kilometer",
        "kg*km": "kg kilometer",
        "kg-km": "kg kilometer",
        "kg km": "kg kilometer",
    }
    return aliases.get(low, _display_text(unit))


def _make_display_node(unit: Any, flow_name: Any) -> str:
    unit_s = _display_text(_unit_alias(unit))
    flow_s = _display_text(flow_name)
    if unit_s and flow_s:
        return f"{unit_s} {flow_s}"
    return unit_s or flow_s


def _make_node_key(unit: Any, flow_name: Any) -> str:
    return _canonical_text(_make_display_node(unit, flow_name))



def _row_unit(row: dict[str, Any]) -> Any:
    return row.get("unit") if row.get("unit") not in (None, "") else row.get("units")


def _row_amount(row: dict[str, Any]) -> Any:
    return row.get("amount") if row.get("amount") not in (None, "") else row.get("value")


def _safe_json_loads(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        return {"raw_metadata": value}


def _ensure_metadata(row: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("metadata")
    if isinstance(raw, dict):
        return raw
    parsed = _safe_json_loads(raw)
    if isinstance(parsed, dict):
        return parsed
    return {"raw_metadata": raw}


def _parse_functional_unit(functional_unit: str) -> dict[str, Any]:
    text = _norm_space(functional_unit)
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s+([^\s]+)\s+(.+?)\s*$", text)
    if not m:
        return {
            "amount": 1.0,
            "unit": "",
            "product": text,
            "display_node": text,
            "node_key": _canonical_text(text),
            "raw": functional_unit,
            "parse_warning": "Could not parse numeric functional unit; using raw text as target node.",
        }

    amount = float(m.group(1))
    unit = _unit_alias(m.group(2))
    product = _display_text(m.group(3))
    return {
        "amount": amount,
        "unit": unit,
        "product": product,
        "display_node": _make_display_node(unit, product),
        "node_key": _make_node_key(unit, product),
        "raw": functional_unit,
        "parse_warning": None,
    }


def _parse_ratio_unit(unit: Any, denominator_flow_hint: Any = None) -> dict[str, Any]:
    """Parse both slash ratios and LCI-table exponent ratios.

    Supported examples:
    - mass per mass of an upstream intermediate
    - energy per mass of an intermediate product
    - electricity per energy of a target product

    The exponent style is common in published LCI tables. The previous
    parser only recognized slash notation, which caused full passthrough
    for many literature LCIs.
    """
    raw = _norm_space(unit).replace("−", "-").replace("–", "-").replace("—", "-")
    if not raw:
        return {
            "raw_unit": unit,
            "is_ratio": False,
            "numerator_unit": "",
            "denominator_unit": None,
            "denominator_flow": None,
            "denominator_display_node": None,
            "denominator_node_key": None,
        }

    # Slash notation: g/kg upstream product or MJ/kg intermediate product
    if "/" in raw:
        numerator, denominator = raw.split("/", 1)
        numerator_unit = _unit_alias(numerator)
        denominator = _norm_space(denominator)
        parts = denominator.split(" ", 1)
        if len(parts) == 1:
            denominator_unit = _unit_alias(parts[0])
            denominator_flow = _display_text(denominator_flow_hint or "")
        else:
            denominator_unit = _unit_alias(parts[0])
            denominator_flow = _display_text(denominator_flow_hint or parts[1])
        return {
            "raw_unit": unit,
            "is_ratio": True,
            "numerator_unit": numerator_unit,
            "denominator_unit": denominator_unit,
            "denominator_flow": denominator_flow,
            "denominator_display_node": _make_display_node(denominator_unit, denominator_flow),
            "denominator_node_key": _make_node_key(denominator_unit, denominator_flow),
        }

    # Exponent notation used in tables: "g kg^-1 upstream product", "MJ kg-1 intermediate product".
    # The numerator unit is everything before the denominator unit token.
    m = re.match(
        r"^\s*(?P<num>.+?)\s+(?P<den>[A-Za-zµμ]+)\s*(?:\^?\s*-?1|-1)\s*(?P<flow>.+?)\s*$",
        raw,
        flags=re.IGNORECASE,
    )
    if m:
        numerator_unit = _unit_alias(m.group("num"))
        denominator_unit = _unit_alias(m.group("den"))
        denominator_flow = _display_text(denominator_flow_hint or m.group("flow"))
        return {
            "raw_unit": unit,
            "is_ratio": True,
            "numerator_unit": numerator_unit,
            "denominator_unit": denominator_unit,
            "denominator_flow": denominator_flow,
            "denominator_display_node": _make_display_node(denominator_unit, denominator_flow),
            "denominator_node_key": _make_node_key(denominator_unit, denominator_flow),
        }

    u = _unit_alias(raw)
    return {
        "raw_unit": unit,
        "is_ratio": False,
        "numerator_unit": u,
        "denominator_unit": None,
        "denominator_flow": None,
        "denominator_display_node": None,
        "denominator_node_key": None,
    }


def _record_display_node(row: dict[str, Any], numerator_unit: str | None = None) -> str:
    unit = numerator_unit or _parse_ratio_unit(_row_unit(row) or "", row.get("denominator_flow")).get("numerator_unit") or ""
    return _make_display_node(unit, row.get("flow_name") or "")


def _record_node_key(row: dict[str, Any], numerator_unit: str | None = None) -> str:
    unit = numerator_unit or _parse_ratio_unit(_row_unit(row) or "", row.get("denominator_flow")).get("numerator_unit") or ""
    return _make_node_key(unit, row.get("flow_name") or "")


def _looks_like_transport(row: dict[str, Any]) -> bool:
    tokens = _canonical_text(
        " ".join(
            [
                str(row.get("flow_name") or ""),
                str(row.get("flow_type") or ""),
                str(row.get("stage") or ""),
                str(row.get("process_name") or ""),
                str(row.get("notes") or ""),
            ]
        )
    )
    return any(t in tokens for t in ["transport", "freight", "lorry", "truck", "shipping"])


def _looks_like_target_product(row: dict[str, Any], fu: dict[str, Any]) -> bool:
    flow_name = _canonical_text(row.get("flow_name", ""))
    direction = _canonical_text(row.get("direction", ""))
    flow_type = _canonical_text(row.get("flow_type", ""))
    product = _canonical_text(fu.get("product", ""))

    if direction != "output":
        return False
    if "product" not in flow_type:
        return False
    return bool(product and (product in flow_name or flow_name in product))


def _append_note(existing: Any, addition: str) -> str:
    old = _norm_space(existing)
    if not old:
        return addition
    if addition in old:
        return old
    return f"{old}; {addition}"


def _load_csv(path: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    p = Path(path)
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(r) for r in reader]
        fieldnames = list(reader.fieldnames or [])
    return rows, fieldnames


def _write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    required = [
        "record_id",
        "stage",
        "flow_name",
        "flow_type",
        "direction",
        "amount",
        "unit",
        "process_name",
        "notes",
        "source_basis",
        "metadata",
    ]

    out_fields = list(fieldnames)
    for col in required:
        if col not in out_fields:
            out_fields.append(col)

    seen = set(out_fields)
    for row in rows:
        for key in row.keys():
            if key not in seen:
                out_fields.append(key)
                seen.add(key)

    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            safe = {}
            for key in out_fields:
                value = row.get(key, "")
                if isinstance(value, (dict, list)):
                    safe[key] = json.dumps(value, ensure_ascii=False)
                else:
                    safe[key] = value
            writer.writerow(safe)


def _is_coproduct_record(row: dict[str, Any]) -> bool:
    """Return True for structural coproduct output records.

    Uses structured fields first. Name fallback is only used for explicit
    co-product labels already present in the LCI table, not for specific flows.
    """
    role = _canonical_text(row.get("role_hint"))
    flow_type = _canonical_text(row.get("flow_type"))
    direction = _canonical_text(row.get("direction"))
    name = _canonical_text(row.get("flow_name"))
    if any(t in role for t in ["co_product", "coproduct", "co-product"]):
        return True
    if any(t in flow_type for t in ["co_product", "coproduct", "co-product"]):
        return True
    return direction == "output" and ("co-product" in name or "coproduct" in name)


def _is_target_product_record(row: dict[str, Any], fu: dict[str, Any]) -> bool:
    role = _canonical_text(row.get("role_hint"))
    direction = _canonical_text(row.get("direction"))
    flow_type = _canonical_text(row.get("flow_type"))
    flow_name = _canonical_text(row.get("flow_name"))
    product = _canonical_text(fu.get("product"))
    if "target_product" in role:
        return True
    if direction != "output":
        return False
    if "product" not in flow_type and "output" not in flow_type:
        return False
    return bool(product and (product in flow_name or flow_name in product))


def _is_structural_output_relation(row: dict[str, Any], fu: dict[str, Any]) -> bool:
    """True when a ratio row is a structural foreground output/yield relation.

    This is deliberately structure-driven. It does not say that a named flow
    by a specific flow name is always a connector. It only says that a
    ratio row marked by the table/LLM as an output, target product, intermediate,
    biomass, or foreground connector can be used as an invertible foreground
    yield edge. Co-products are excluded from normalization denominators.
    """
    if _is_coproduct_record(row):
        return False
    parsed = _parse_ratio_unit(_row_unit(row) or row.get("units") or "", row.get("denominator_flow"))
    if not parsed.get("is_ratio"):
        return False
    direction = _canonical_text(row.get("direction"))
    role = _canonical_text(row.get("role_hint"))
    flow_type = _canonical_text(row.get("flow_type"))
    if _is_target_product_record(row, fu):
        return True
    if "foreground_connector" in role or "normalization_relation" in role:
        return True
    if direction == "output" and any(t in flow_type for t in ["product", "intermediate", "biomass", "output"]):
        return True
    return False


# Backward-compatible name used by previous graph builder code.
def _is_invertible_output_relation(row: dict[str, Any], fu: dict[str, Any]) -> bool:
    return _is_structural_output_relation(row, fu)



def _target_product_output_relations_any_unit(
    rows: list[dict[str, Any]],
    fu: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return target-product output/yield rows even when their numerator unit
    differs from the requested FU unit.

    Example: the FU is ``1 MJ jet fuel`` while the LCI gives
    ``0.07 kg jet fuel kg^-1 syncrude``. The kg product node can be seeded
    from the energy FU through a reviewed LHV profile, and then the structural
    graph can invert the syncrude and biomass yield chain.
    """
    out: list[dict[str, Any]] = []
    for row in rows:
        amount = _safe_float(_row_amount(row))
        parsed = _parse_ratio_unit(_row_unit(row) or "", row.get("denominator_flow"))
        if amount is None or amount == 0 or not parsed.get("is_ratio"):
            continue
        if not _is_target_product_record(row, fu):
            continue
        denom_key = parsed.get("denominator_node_key")
        if not denom_key:
            continue
        numerator_unit = parsed.get("numerator_unit") or ""
        out.append(
            {
                "row": row,
                "amount": amount,
                "raw_unit": _row_unit(row),
                "numerator_unit": numerator_unit,
                "out_display": _record_display_node(row, numerator_unit),
                "out_key": _record_node_key(row, numerator_unit),
                "denominator_display_node": parsed.get("denominator_display_node"),
                "denominator_node_key": denom_key,
            }
        )
    return out


def _seed_target_product_basis_with_unit_profile(
    *,
    rows: list[dict[str, Any]],
    fu: dict[str, Any],
    set_basis,
    add_edge,
    issues: list[dict[str, Any]],
) -> bool:
    """Seed an alternate target-product basis from a configured unit bridge.

    This is the generic bridge for LCIs that report the final fuel/product yield
    in mass while the user or LLM selected an energy FU, or vice versa. It uses
    configured reviewed profiles and writes an explicit assumption edge; it does
    not hard-code a flow-specific exception.
    """
    target_unit = _unit_alias(fu.get("unit") or "")
    target_amount = float(fu.get("amount") or 1.0)
    target_display = fu.get("display_node")
    target_key = fu.get("node_key")
    profiles = load_unit_bridge_profiles()

    for rel in _target_product_output_relations_any_unit(rows, fu):
        out_unit = _unit_alias(rel.get("numerator_unit") or "")
        if not out_unit or out_unit == target_unit:
            continue
        bridge = find_unit_bridge(
            flow_name=str(rel["row"].get("flow_name") or fu.get("product") or ""),
            from_unit=target_unit,
            to_unit=out_unit,
            profiles=profiles,
        )
        if not bridge:
            continue
        factor = _safe_float(bridge.get("factor"))
        if factor is None:
            continue
        out_per_fu = target_amount * factor
        if set_basis(rel["out_key"], rel["out_display"], out_per_fu, source="target_product_unit_bridge_assumption"):
            add_edge(
                {
                    "from_node": target_display,
                    "to_node": rel["out_display"],
                    "from_node_key": target_key,
                    "to_node_key": rel["out_key"],
                    "factor": factor,
                    "derived_to_node_per_fu": out_per_fu,
                    "kind": "target_product_unit_bridge_assumption" if bridge.get("requires_review") else "target_product_unit_bridge",
                    "record_id": rel["row"].get("record_id"),
                    "flow_name": rel["row"].get("flow_name"),
                    "raw_unit": rel.get("raw_unit"),
                    "profile_id": bridge.get("profile_id"),
                    "description": bridge.get("description"),
                    "source": bridge.get("source", "configured_unit_bridge_profile"),
                    "assumption_required": bool(bridge.get("requires_review")),
                    "result_grade_effect": "screening_with_assumption" if bridge.get("requires_review") else "none",
                }
            )
            issues.append(
                {
                    "level": "assumption" if bridge.get("requires_review") else "info",
                    "record_id": rel["row"].get("record_id"),
                    "flow_name": rel["row"].get("flow_name"),
                    "message": (
                        f"Seeded target-product basis {rel['out_display']} per FU = {out_per_fu:.12g} "
                        f"using configured unit bridge {bridge.get('profile_id')}."
                    ),
                    "assumption_required": bool(bridge.get("requires_review")),
                }
            )
            return True
    return False

def _find_target_output_relation(
    rows: list[dict[str, Any]],
    fu: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    target_unit = _unit_alias(fu.get("unit") or "")
    target_amount = float(fu.get("amount") or 1.0)

    for row in rows:
        amount = _safe_float(_row_amount(row))
        parsed = _parse_ratio_unit(_row_unit(row) or "", row.get("denominator_flow"))

        if amount is None or amount == 0:
            continue
        if not parsed.get("is_ratio"):
            continue
        if _unit_alias(parsed.get("numerator_unit") or "") != target_unit:
            continue
        if not _is_target_product_record(row, fu):
            continue

        denom_key = parsed.get("denominator_node_key")
        denom_display = parsed.get("denominator_display_node")
        if not denom_key:
            continue

        relation = {
            "kind": "target_product_output_relation",
            "record_id": row.get("record_id"),
            "flow_name": row.get("flow_name"),
            "amount": amount,
            "raw_unit": _row_unit(row),
            "target_display_node": fu.get("display_node"),
            "target_node_key": fu.get("node_key"),
            "denominator_display_node": denom_display,
            "denominator_node_key": denom_key,
            "denominator_per_fu": target_amount / amount,
        }
        return row, relation

    return None, None


def _edge_key(edge: dict[str, Any]) -> tuple[Any, ...]:
    return (
        edge.get("kind"),
        edge.get("record_id"),
        edge.get("from_node_key"),
        edge.get("to_node_key"),
    )


def _derive_basis_relations(
    rows: list[dict[str, Any]],
    fu: dict[str, Any],
    semantic_plan: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Solve foreground basis amounts per functional unit.

    Important design rule:
    - per_fu stores basis/intermediate nodes that can be used as denominators.
    - Ordinary external input rows do not create new denominator basis nodes,
      even when their output node name repeats (e.g. multiple electricity rows).
    - Structural output/yield rows may create or invert denominator nodes because
      they represent foreground conversion chain relations.
    """
    per_fu: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    edge_keys: set[tuple[Any, ...]] = set()
    issues: list[dict[str, Any]] = []

    def add_edge(edge: dict[str, Any]) -> bool:
        k = _edge_key(edge)
        if k in edge_keys:
            return False
        edge_keys.add(k)
        edges.append(edge)
        return True

    def set_basis(node_key: str | None, display_node: str | None, amount: float, *, source: str) -> bool:
        if not node_key:
            return False
        if node_key in per_fu:
            return False
        per_fu[node_key] = {"amount": amount, "display_node": display_node, "source": source}
        return True

    target_key = fu.get("node_key")
    target_display = fu.get("display_node")
    target_amount = float(fu.get("amount") or 1.0)

    if target_key:
        set_basis(target_key, target_display, target_amount, source="functional_unit")
        add_edge(
            {
                "from_node": target_display,
                "to_node": target_display,
                "from_node_key": target_key,
                "to_node_key": target_key,
                "factor": 1.0,
                "kind": "target_functional_unit",
                "source": "functional_unit",
            }
        )

    _, target_relation = _find_target_output_relation(rows, fu)
    if target_relation:
        denom_key = target_relation["denominator_node_key"]
        denom_display = target_relation["denominator_display_node"]
        denom_per_fu = float(target_relation["denominator_per_fu"])
        set_basis(denom_key, denom_display, denom_per_fu, source="target_product_output_relation")
        add_edge(
            {
                "from_node": denom_display,
                "to_node": target_display,
                "from_node_key": denom_key,
                "to_node_key": target_key,
                "factor": float(target_relation["amount"]),
                "inverse_factor_per_fu": denom_per_fu,
                "kind": "target_product_output_relation",
                "record_id": target_relation.get("record_id"),
                "flow_name": target_relation.get("flow_name"),
                "raw_unit": target_relation.get("raw_unit"),
            }
        )
        issues.append(
            {
                "level": "info",
                "record_id": target_relation.get("record_id"),
                "flow_name": target_relation.get("flow_name"),
                "message": f"Detected target product relation: {denom_display} per FU = {denom_per_fu:.12g}.",
            }
        )
    else:
        seeded = _seed_target_product_basis_with_unit_profile(
            rows=rows,
            fu=fu,
            set_basis=set_basis,
            add_edge=add_edge,
            issues=issues,
        )
        if not seeded:
            issues.append(
                {
                    "level": "warning",
                    "record_id": None,
                    "flow_name": None,
                    "message": "No explicit target product output relation or configured target-product unit bridge was found.",
                }
            )

    denominator_reference_keys: set[str] = set()
    for _row in rows:
        _parsed = _parse_ratio_unit(_row_unit(_row) or "", _row.get("denominator_flow"))
        if _parsed.get("denominator_node_key"):
            denominator_reference_keys.add(str(_parsed.get("denominator_node_key")))

    changed = True
    max_iter = max(3, len(rows) + 3)

    for _ in range(max_iter):
        if not changed:
            break
        changed = False

        for row in rows:
            amount = _safe_float(_row_amount(row))
            if amount is None or amount == 0:
                continue

            parsed = _parse_ratio_unit(_row_unit(row) or "", row.get("denominator_flow"))
            if not parsed.get("is_ratio"):
                continue

            denom_key = parsed.get("denominator_node_key")
            denom_display = parsed.get("denominator_display_node")
            numerator_unit = parsed.get("numerator_unit") or ""
            out_key = _record_node_key(row, numerator_unit)
            out_display = _record_display_node(row, numerator_unit)
            structural_output = _is_structural_output_relation(row, fu)

            # Invert structural foreground output/yield relations when the
            # produced intermediate is already known per FU.
            if structural_output and out_key in per_fu and denom_key and denom_key not in per_fu:
                inverse_derived = float(per_fu[out_key]["amount"]) / amount
                if set_basis(denom_key, denom_display, inverse_derived, source="inverse_output_relation"):
                    changed = True
                    add_edge(
                        {
                            "from_node": out_display,
                            "to_node": denom_display,
                            "from_node_key": out_key,
                            "to_node_key": denom_key,
                            "factor": 1.0 / amount,
                            "derived_to_node_per_fu": inverse_derived,
                            "kind": "inverse_output_relation",
                            "record_id": row.get("record_id"),
                            "flow_name": row.get("flow_name"),
                            "raw_unit": _row_unit(row),
                        }
                    )
                    issues.append(
                        {
                            "level": "info",
                            "record_id": row.get("record_id"),
                            "flow_name": row.get("flow_name"),
                            "message": f"Derived inverse foreground relation: {denom_display} per FU = {inverse_derived:.12g}.",
                        }
                    )

            # Forward relation when denominator basis is known. Always record an
            # edge for audit. Only structural output rows create reusable basis
            # nodes; ordinary input rows are exchanges and should not become
            # graph basis nodes.
            if denom_key and denom_key in per_fu:
                basis_per_fu = float(per_fu[denom_key]["amount"])
                derived = amount * basis_per_fu
                add_edge(
                    {
                        "from_node": denom_display,
                        "to_node": out_display,
                        "from_node_key": denom_key,
                        "to_node_key": out_key,
                        "factor": amount,
                        "derived_to_node_per_fu": derived,
                        "kind": "structural_output_relation" if structural_output else "ratio_record_relation",
                        "record_id": row.get("record_id"),
                        "flow_name": row.get("flow_name"),
                        "raw_unit": _row_unit(row),
                    }
                )
                basis_needed_downstream = out_key in denominator_reference_keys
                if (structural_output or basis_needed_downstream) and out_key not in per_fu:
                    basis_source = "structural_output_relation" if structural_output else "derived_exchange_basis_for_nested_ratio"
                    if set_basis(out_key, out_display, derived, source=basis_source):
                        changed = True
                        issues.append(
                            {
                                "level": "info",
                                "record_id": row.get("record_id"),
                                "flow_name": row.get("flow_name"),
                                "message": f"Derived {'structural output' if structural_output else 'nested ratio exchange'} basis: {out_display} per FU = {derived:.12g}.",
                            }
                        )

    return per_fu, edges, issues

def _find_transported_mass_kg_per_fu(
    per_fu: dict[str, dict[str, Any]],
    transport_row: dict[str, Any],
) -> tuple[float | None, dict[str, Any] | None]:
    stage_text = _canonical_text(
        " ".join(
            [
                str(transport_row.get("stage") or ""),
                str(transport_row.get("process_name") or ""),
                str(transport_row.get("notes") or ""),
            ]
        )
    )

    kg_nodes = {
        key: value
        for key, value in per_fu.items()
        if key.startswith("kg ") and float(value.get("amount") or 0) > 0
    }

    if not kg_nodes:
        return None, {
            "selection_rule": "no_kg_mass_node_available",
            "reason": "No kg-based mass node exists in the conversion graph.",
        }

    for key, value in kg_nodes.items():
        flow_part = key[3:] if key.startswith("kg ") else key
        if flow_part and flow_part in stage_text:
            return float(value["amount"]), {
                "node": value.get("display_node"),
                "node_key": key,
                "selection_rule": "stage_mentions_mass_node",
                "reason": f"Transport stage/process mentions {flow_part}.",
            }

    feedstock_keywords = [
        "feedstock",
        "grain",
        "biomass",
        "wood",
        "stover",
        "sugar",
        "oilseed",
        "oil",
        "waste",
        "material",
    ]
    for key, value in kg_nodes.items():
        if any(k in key for k in feedstock_keywords):
            return float(value["amount"]), {
                "node": value.get("display_node"),
                "node_key": key,
                "selection_rule": "feedstock_like_mass_node",
                "reason": f"Selected feedstock-like transported mass node {value.get('display_node')}.",
            }

    if len(kg_nodes) == 1:
        key, value = next(iter(kg_nodes.items()))
        return float(value["amount"]), {
            "node": value.get("display_node"),
            "node_key": key,
            "selection_rule": "single_available_kg_node",
            "reason": f"Only one positive kg node is available: {value.get('display_node')}.",
        }

    return None, {
        "selection_rule": "ambiguous_or_missing_transported_mass",
        "available_kg_nodes": {
            key: {
                "display_node": value.get("display_node"),
                "amount": value.get("amount"),
            }
            for key, value in kg_nodes.items()
        },
        "reason": "Could not infer which mass basis should be paired with transport distance.",
    }


def _normalize_transport_distance_row(
    row: dict[str, Any],
    per_fu: dict[str, dict[str, Any]],
    functional_unit: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    out = deepcopy(row)
    metadata = _ensure_metadata(out)

    amount = _safe_float(_row_amount(out))
    parsed = _parse_ratio_unit(_row_unit(out) or "", out.get("denominator_flow"))
    unit = _unit_alias(parsed.get("numerator_unit") or _row_unit(out) or "")

    audit = {
        "record_id": out.get("record_id"),
        "flow_name": out.get("flow_name"),
        "normalization_type": "transport_distance_to_ton_kilometer",
        "raw_amount": _row_amount(out),
        "raw_unit": _row_unit(out),
        "target_functional_unit": functional_unit,
        "status": "not_applied",
    }

    if amount is None:
        audit["status"] = "failed"
        audit["reason"] = "non_numeric_transport_distance"
        metadata["normalization_audit"] = audit
        out["metadata"] = metadata
        return out, audit

    if unit not in {"miles", "km"}:
        audit["status"] = "failed"
        audit["reason"] = f"unsupported_transport_distance_unit:{unit}"
        metadata["normalization_audit"] = audit
        out["metadata"] = metadata
        return out, audit

    transported_mass_kg, mass_audit = _find_transported_mass_kg_per_fu(per_fu, out)
    audit["transported_mass_inference"] = mass_audit

    if transported_mass_kg is None:
        audit["status"] = "failed"
        audit["reason"] = "missing_or_ambiguous_transported_mass_kg_per_fu"
        metadata["normalization_audit"] = audit
        out["metadata"] = metadata
        return out, audit

    distance_km = amount * MILE_TO_KM if unit == "miles" else amount
    ton_km = distance_km * transported_mass_kg / KG_PER_TONNE

    out["amount"] = f"{ton_km:.12g}"
    out["unit"] = "ton kilometer"
    out["source_basis"] = functional_unit
    out["notes"] = _append_note(
        out.get("notes"),
        (
            f"Normalized transport distance to ton kilometer: "
            f"{amount:g} {unit} × {distance_km / amount if amount else 0:.6g} km/{unit} "
            f"× {transported_mass_kg:.12g} kg/FU ÷ 1000"
        ),
    )

    audit.update(
        {
            "status": "normalized",
            "raw_distance": amount,
            "raw_distance_unit": unit,
            "distance_km": distance_km,
            "transported_mass_kg_per_fu": transported_mass_kg,
            "normalized_amount": ton_km,
            "normalized_unit": "ton kilometer",
        }
    )

    metadata["normalization_audit"] = audit
    out["metadata"] = metadata
    return out, audit


def _normalize_ratio_row(
    row: dict[str, Any],
    per_fu: dict[str, dict[str, Any]],
    functional_unit: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    out = deepcopy(row)
    metadata = _ensure_metadata(out)

    amount = _safe_float(_row_amount(out))
    parsed = _parse_ratio_unit(_row_unit(out) or "", out.get("denominator_flow"))

    audit = {
        "record_id": out.get("record_id"),
        "flow_name": out.get("flow_name"),
        "normalization_type": "ratio_basis_to_functional_unit",
        "raw_amount": _row_amount(out),
        "raw_unit": _row_unit(out),
        "target_functional_unit": functional_unit,
        "status": "not_applied",
    }

    if amount is None:
        audit["status"] = "failed"
        audit["reason"] = "non_numeric_amount"
        metadata["normalization_audit"] = audit
        out["metadata"] = metadata
        return out, audit

    if not parsed.get("is_ratio"):
        audit["status"] = "passthrough"
        audit["reason"] = "unit_is_not_ratio"
        metadata["normalization_audit"] = audit
        out["metadata"] = metadata
        return out, audit

    denom_key = parsed.get("denominator_node_key")
    denom_display = parsed.get("denominator_display_node")
    numerator_unit = parsed.get("numerator_unit") or ""

    if denom_key not in per_fu:
        audit["status"] = "failed"
        audit["reason"] = "missing_denominator_basis_relation"
        audit["denominator_display_node"] = denom_display
        audit["denominator_node_key"] = denom_key
        metadata["normalization_audit"] = audit
        out["metadata"] = metadata
        return out, audit

    basis_per_fu = float(per_fu[denom_key]["amount"])
    normalized_amount = amount * basis_per_fu

    # Literature transport rows are sometimes reported as mass-distance per
    # denominator mass, e.g. "kg mile kg^-1 miscanthus". Convert these to the
    # Brightway-friendly transport-service unit ton kilometer after the graph
    # has propagated the denominator basis.
    num_alias = _unit_alias(numerator_unit)
    if num_alias == "kg mile":
        normalized_amount = normalized_amount * MILE_TO_KM / KG_PER_TONNE
        numerator_unit = "ton kilometer"
    elif num_alias == "kg kilometer":
        normalized_amount = normalized_amount / KG_PER_TONNE
        numerator_unit = "ton kilometer"

    out["amount"] = f"{normalized_amount:.12g}"
    out["unit"] = numerator_unit
    out["source_basis"] = functional_unit
    out["notes"] = _append_note(
        out.get("notes"),
        f"Normalized from {amount:g} {_row_unit(row)} using {denom_display} per FU = {basis_per_fu:.12g}.",
    )

    audit.update(
        {
            "status": "normalized",
            "denominator_display_node": denom_display,
            "denominator_node_key": denom_key,
            "basis_amount_per_fu": basis_per_fu,
            "normalized_amount": normalized_amount,
            "normalized_unit": numerator_unit,
        }
    )

    metadata["normalization_audit"] = audit
    out["metadata"] = metadata
    return out, audit


def _normalize_passthrough_row(
    row: dict[str, Any],
    functional_unit: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    out = deepcopy(row)
    metadata = _ensure_metadata(out)
    parsed = _parse_ratio_unit(_row_unit(out) or "", out.get("denominator_flow"))

    out["unit"] = parsed.get("numerator_unit") or _row_unit(out) or ""
    out["source_basis"] = out.get("source_basis") or functional_unit

    audit = {
        "record_id": out.get("record_id"),
        "flow_name": out.get("flow_name"),
        "normalization_type": "passthrough_or_already_per_functional_unit",
        "raw_amount": _row_amount(out),
        "raw_unit": _row_unit(row),
        "target_functional_unit": functional_unit,
        "status": "passthrough",
        "reason": "unit_is_not_ratio_and_not_transport_distance",
    }

    metadata["normalization_audit"] = audit
    out["metadata"] = metadata
    return out, audit




# N54C_CONTEXT_INDICATOR_ROWS_EXCLUDED_V1

def _n54c_row_text(row: dict[str, Any]) -> str:
    return _canonical_text(
        " ".join(
            str(row.get(k) or "")
            for k in ["flow_name", "unit", "flow_type", "direction", "stage", "process_name", "notes", "source_basis"]
        )
    )


def _n54c_is_context_indicator_or_capacity_row(row: dict[str, Any]) -> bool:
    """Generic filter for rows that are study context, equipment capacity, or reported indicators.

    These are not external technosphere inputs and should not become denominator
    requirements in the foreground normalization graph.
    """
    text = _n54c_row_text(row)
    unit = _canonical_text(_row_unit(row))
    name = _canonical_text(row.get("flow_name"))

    if not text:
        return False

    strong_context_tokens = [
        "capacity",
        "kg/h capacity",
        "kg h-1 capacity",
        "kg per hour capacity",
        "throughput",
        "plant capacity",
        "boiler capacity",
        "furnace capacity",
        "industrial furnace",
        "average gwp",
        "gwp including",
        "gwp excluding",
        "global warming potential",
        "carbon footprint",
        "kg co2-eq",
        "kg co2 eq",
        "co2-eq/t",
        "co2-eq per",
        "kg co2e",
        "reported indicator",
        "study indicator",
        "impact result",
        "lcia result",
        "average ethanol production",
        "average production",
        "gasoline substitution",
        "substitution credit",
    ]

    if any(tok in text for tok in strong_context_tokens):
        return True

    # Any row whose unit is an LCIA result intensity is not an inventory exchange.
    if any(tok in unit for tok in ["co2-eq", "co2 eq", "co2e", "kgco2"]):
        return True

    # Summary metrics often include "average" + a production/yield/result term.
    if "average" in text and any(tok in text for tok in ["production", "yield", "gwp", "impact", "result"]):
        return True

    return False


def _n54c_mark_context_indicator_row(row: dict[str, Any], functional_unit: str) -> tuple[dict[str, Any], dict[str, Any]]:
    out = deepcopy(row)
    metadata = _ensure_metadata(out)

    policy = metadata.get("calculation_policy")
    if not isinstance(policy, dict):
        policy = {}

    policy.update({
        "include_in_mapping": False,
        "include_in_calculation": False,
        "calculation_route": "lci_sg_mapping_not_required_context_indicator_or_capacity",
        "mapping_quality": "context_indicator_not_inventory_exchange",
        "risk_level": None,
        "required_human_check": False,
        "policy_source": "n54c_context_indicator_filter",
        "veto_reason": "context_capacity_or_reported_indicator_not_inventory_exchange",
    })

    metadata["calculation_policy"] = policy
    metadata.setdefault("lci_sg", {})
    if isinstance(metadata["lci_sg"], dict):
        metadata["lci_sg"].update({
            "mapping_eligible": False,
            "mapping_route": "lci_sg_mapping_not_required_context_indicator_or_capacity",
            "mapping_exclusion_reason": "context_capacity_or_reported_indicator_not_inventory_exchange",
        })

    out["metadata"] = metadata
    out["flow_type"] = "informational_record"
    out["direction"] = "context"
    out["role_hint"] = "informational_record"
    out["review_state"] = "lci_sg_internal_or_structural_excluded"
    out["object_type"] = "lci_sg_excluded_non_external_exchange"
    out["source_basis"] = out.get("source_basis") or functional_unit
    out["notes"] = _append_note(
        out.get("notes"),
        "Excluded from inventory calculation by N54C: context/capacity/reported-indicator row, not an external exchange.",
    )

    audit = {
        "record_id": out.get("record_id"),
        "flow_name": out.get("flow_name"),
        "normalization_type": "context_indicator_or_capacity_exclusion",
        "raw_amount": _row_amount(row),
        "raw_unit": _row_unit(row),
        "target_functional_unit": functional_unit,
        "status": "excluded",
        "reason": "context_capacity_or_reported_indicator_not_inventory_exchange",
    }
    metadata["normalization_audit"] = audit
    return out, audit


def normalize_rows(
    rows: list[dict[str, Any]],
    *,
    functional_unit: str,
    semantic_plan: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    semantic_plan = semantic_plan or {}
    fu = _parse_functional_unit(functional_unit)

    per_fu, edges, graph_issues = _derive_basis_relations(rows, fu, semantic_plan)

    normalized_rows = []
    record_audits = []

    counts = {
        "normalized_records": 0,
        "passthrough_records": 0,
        "failed_records": 0,
        "transport_normalized_records": 0,
    }

    for row in rows:
        # N54C_CONTEXT_INDICATOR_ROWS_EXCLUDED_V1
        if _n54c_is_context_indicator_or_capacity_row(row):
            out, audit = _n54c_mark_context_indicator_row(row, functional_unit)
        else:
            parsed = _parse_ratio_unit(_row_unit(row) or "", row.get("denominator_flow"))
            unit = _unit_alias(parsed.get("numerator_unit") or _row_unit(row) or "")

            if _looks_like_transport(row) and unit in {"miles", "km"}:
                out, audit = _normalize_transport_distance_row(row, per_fu, functional_unit)
            elif parsed.get("is_ratio"):
                out, audit = _normalize_ratio_row(row, per_fu, functional_unit)
            else:
                out, audit = _normalize_passthrough_row(row, functional_unit)

        status = audit.get("status")
        if status == "normalized":
            counts["normalized_records"] += 1
            if audit.get("normalization_type") == "transport_distance_to_ton_kilometer":
                counts["transport_normalized_records"] += 1
        elif status == "failed":
            counts["failed_records"] += 1
        else:
            counts["passthrough_records"] += 1

        normalized_rows.append(out)
        record_audits.append(audit)

    report = {
        "normalization_backend": "structure_driven_conversion_graph_v4_foreground_chain",
        "target_functional_unit": functional_unit,
        "functional_unit_parse": fu,
        "semantic_plan_used": bool(semantic_plan),
        "semantic_plan_summary": {
            "product_family": (
                semantic_plan.get("product_context", {}).get("product_family")
                or semantic_plan.get("product_family")
            ),
            "functional_unit_type": (
                semantic_plan.get("product_context", {}).get("functional_unit_type")
                or semantic_plan.get("functional_unit_type")
            ),
            "inventory_basis_type": (
                semantic_plan.get("inventory_context", {}).get("inventory_basis_type")
                or semantic_plan.get("inventory_basis_type")
            ),
            "normalization_strategy": (
                semantic_plan.get("inventory_context", {}).get("normalization_strategy")
                or semantic_plan.get("normalization_strategy")
            ),
            "allocation_guidance": semantic_plan.get("allocation_guidance")
            or semantic_plan.get("allocation_recommendation"),
        },
        "records_in": len(rows),
        "records_out": len(normalized_rows),
        **counts,
        "basis_amounts_per_functional_unit": {
            key: {
                "display_node": value.get("display_node"),
                "amount": value.get("amount"),
            }
            for key, value in per_fu.items()
        },
        "conversion_edges": edges,
        "foreground_connector_record_ids": sorted({
            str(e.get("record_id"))
            for e in edges
            if e.get("kind") == "inverse_output_relation" and e.get("record_id")
        }),
        "issues": graph_issues,
        "record_audits": record_audits,
        "failed_record_audits": [a for a in record_audits if a.get("status") == "failed"],
    }
    return normalized_rows, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize interpreted/original LCI CSV with mixed basis units to a target functional unit."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--functional-unit", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--semantic-plan", default=None)
    parser.add_argument("--foreground-graph", default=None, help="Optional foreground graph JSON for audit linkage.")
    args = parser.parse_args()

    rows, fieldnames = _load_csv(args.input)
    semantic_plan = _read_json(args.semantic_plan)

    normalized_rows, report = normalize_rows(
        rows,
        functional_unit=args.functional_unit,
        semantic_plan=semantic_plan,
    )
    if args.foreground_graph:
        report["foreground_graph_path"] = args.foreground_graph

    _write_csv(args.output, normalized_rows, fieldnames)
    _write_json(args.report, report)

    print("Original/mixed-basis LCI normalization complete")
    print("  input: ", args.input)
    print("  output:", args.output)
    print("  target_functional_unit:", args.functional_unit)
    print("  semantic_plan_used:", bool(semantic_plan))
    print("  normalization_backend:", report.get("normalization_backend"))
    print("  records_in: ", report.get("records_in"))
    print("  records_out:", report.get("records_out"))
    print("  normalized_records:", report.get("normalized_records"))
    print("  transport_normalized_records:", report.get("transport_normalized_records"))
    print("  passthrough_records:", report.get("passthrough_records"))
    print("  failed_records:", report.get("failed_records"))

    print("  conversion_edges:")
    for edge in report.get("conversion_edges", []):
        if edge.get("kind") == "target_functional_unit":
            continue
        print(
            f"    - {edge.get('from_node')} -> {edge.get('to_node')}: "
            f"{edge.get('factor')} ({edge.get('flow_name')})"
        )

    failed = report.get("failed_record_audits") or []
    if failed:
        print("  failed_record_audits:")
        for item in failed:
            print(
                f"    - {item.get('record_id')} | {item.get('flow_name')} | "
                f"{item.get('reason')} | denominator={item.get('denominator_display_node')}"
            )

    print("  normalization_report:", args.report)


if __name__ == "__main__":
    main()
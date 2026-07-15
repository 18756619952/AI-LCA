#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

try:
    from src.llm.openai_compatible_client import call_openai_compatible_chat, detect_openai_compatible_config
except Exception:  # pragma: no cover
    call_openai_compatible_chat = None
    detect_openai_compatible_config = None

ENERGY_TO_MJ = {
    "mj": 1.0,
    "megajoule": 1.0,
    "megajoules": 1.0,
    "kj": 0.001,
    "kilojoule": 0.001,
    "kilojoules": 0.001,
    "kwh": 3.6,
    "kilowatt hour": 3.6,
    "kilowatt-hour": 3.6,
    "wh": 0.0036,
}

MASS_TO_KG = {
    "kg": 1.0,
    "kilogram": 1.0,
    "kilograms": 1.0,
    "g": 0.001,
    "gram": 0.001,
    "grams": 0.001,
    "mg": 0.000001,
    "milligram": 0.000001,
    "milligrams": 0.000001,
    "t": 1000.0,
    "tonne": 1000.0,
    "tonnes": 1000.0,
}

RECYCLED_BALANCE_NOTE_PATTERNS = [
    "recycled",
    "recycle",
    "re-used",
    "reused",
    "recovered",
    "returned",
    "back to",
    "supplied by output",
    "supplied by the output",
    "looped",
    "closed loop",
]

# Strict evidence required for non-energy same-carrier material/fuel netting.
# Generic terms such as "co-product" are deliberately excluded: a co-product
# can be an export, allocation item, or separate product, not necessarily a
# recycled/internal carrier that offsets an input.
STRICT_RECYCLE_OUTPUT_EVIDENCE_PATTERNS = [
    "recycled",
    "recycle",
    "re-used",
    "reused",
    "recovered",
    "returned",
    "back to",
    "returned to",
    "recycled back",
    "supplied by output",
    "supplied by the output",
    "looped",
    "closed loop",
    "internal use",
    "used internally",
    "recycle to",
]

GENERIC_CARRIER_STOPWORDS = {
    "co-product", "coproduct", "co product", "product", "output", "input",
    "recycled", "recycle", "recovered", "market", "for", "the", "a", "an",
}

INTERNAL_STAGE_PATTERNS = [
    "gasification",
    "fischer",
    "ft synthesis",
    "fischer-tropsch",
    "fischer tropsch",
    "syngas",
    "synthesis gas",
    "hydroprocessing",
    "refinery",
    "steam reforming",
    "cogeneration",
    "combined heat",
]

INTERNAL_NOTE_PATTERNS = [
    "internal",
    "internally",
    "onsite",
    "on-site",
    "self-supplied",
    "self supplied",
    "supplied by output",
    "supplied by the output",
    "psa",
    "recycled",
    "recycle",
    "heat integration",
    "internal heat",
    "internal power",
    "process heat",
    "tail gas",
    "off-gas",
    "offgas",
    "co-product",
    "coproduct",
]

EXPLICIT_EXTERNAL_SUPPLY_PATTERNS = [
    "from grid",
    "grid electricity",
    "electricity grid",
    "grid power",
    "power grid",
    "national grid",
    "regional grid",
    "mixed power",
    "power mix",
    "electricity mix",
    "market electricity",
    "market for electricity",
    "purchased electricity",
    "purchased power",
    "external grid",
    "from market",
]

EXPLICIT_INTERNAL_ELECTRICITY_PATTERNS = [
    "internal electricity",
    "internally supplied electricity",
    "internal power",
    "onsite electricity",
    "on-site electricity",
    "onsite power",
    "on-site power",
    "self-supplied electricity",
    "self supplied electricity",
    "self-supplied power",
    "self supplied power",
    "electricity co-product",
    "electricity coproduct",
    "electricity export",
    "exported electricity",
    "avoided electricity",
    "electricity credit",
]

COGENERATION_ELECTRICITY_PATTERNS = [
    "cogenerated electricity",
    "co-generated electricity",
    "cogeneration electricity",
    "electricity from cogeneration",
    "electricity from chp",
    "chp electricity",
    "combined heat and power electricity",
]

STRONG_INTERNAL_OR_CREDIT_ELECTRICITY_PATTERNS = [
    "internal electricity",
    "internally supplied electricity",
    "internal power",
    "onsite electricity",
    "on-site electricity",
    "onsite power",
    "on-site power",
    "self-supplied electricity",
    "self supplied electricity",
    "self-supplied power",
    "self supplied power",
    "electricity co-product",
    "electricity coproduct",
    "electricity export",
    "exported electricity",
    "avoided electricity",
    "electricity credit",
    "surplus electricity",
    "off-gas electricity",
    "offgas electricity",
    "tail gas electricity",
]

CARRIER_ALIASES = {
    "electricity": "electricity",
    "electricity co-product": "electricity",
    "electricity coproduct": "electricity",
    "power": "electricity",
    "steam": "steam",
    "process steam": "steam",
    "heat": "heat",
    "process heat": "heat",
    "hydrogen": "hydrogen",
    "hydrogen co-product": "hydrogen",
    "hydrogen coproduct": "hydrogen",
}


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _lc(value: Any) -> str:
    return _clean(value).lower()


def _read_json(path: str | Path | None) -> dict[str, Any]:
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


def _read_csv(path: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(r) for r in reader], list(reader.fieldnames or [])


def _write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    extra = []
    for row in rows:
        for k in row.keys():
            if k not in fieldnames and k not in extra:
                extra.append(k)
    out_fields = fieldnames + extra
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            safe = {}
            for k in out_fields:
                v = row.get(k, "")
                safe[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
            writer.writerow(safe)


def _parse_metadata(row: dict[str, Any]) -> dict[str, Any]:
    md = row.get("metadata")
    if isinstance(md, dict):
        return dict(md)
    if isinstance(md, str) and md.strip():
        try:
            data = json.loads(md)
            return data if isinstance(data, dict) else {"raw_metadata": md}
        except Exception:
            return {"raw_metadata": md}
    return {}


def _set_metadata(row: dict[str, Any], md: dict[str, Any]) -> None:
    row["metadata"] = json.dumps(md, ensure_ascii=False, sort_keys=True)


def _float(value: Any) -> float | None:
    try:
        x = float(str(value).strip())
        return x if math.isfinite(x) else None
    except Exception:
        return None


def _unit_norm(unit: Any) -> str:
    u = _lc(unit)
    u = u.replace("kw h", "kwh").replace("kw·h", "kwh").replace("kw-h", "kwh")
    return u


def _energy_amount_mj(amount: Any, unit: Any) -> float | None:
    x = _float(amount)
    if x is None:
        return None
    u = _unit_norm(unit)
    return x * ENERGY_TO_MJ[u] if u in ENERGY_TO_MJ else None


def _mass_amount_kg(amount: Any, unit: Any) -> float | None:
    x = _float(amount)
    if x is None:
        return None
    u = _unit_norm(unit)
    return x * MASS_TO_KG[u] if u in MASS_TO_KG else None


def _generic_carrier_key(flow_name: Any) -> str | None:
    text = _lc(flow_name)
    if not text:
        return None
    text = re.sub(r"\bco[-_ ]?product\b", " ", text)
    text = re.sub(r"\bcoproduct\b", " ", text)
    text = re.sub(r"\b(recycled|recycle|recovered|output|input|product)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    if not text:
        return None
    # Keep short chemical/fuel carrier names stable, e.g. propane, diesel, gasoline, solvent names.
    tokens = [t for t in text.split() if t and t not in GENERIC_CARRIER_STOPWORDS]
    return " ".join(tokens) if tokens else None


def _base_amount_for_unit(amount: Any, unit: Any) -> tuple[float | None, str | None]:
    mj = _energy_amount_mj(amount, unit)
    if mj is not None:
        return mj, "MJ"
    kg = _mass_amount_kg(amount, unit)
    if kg is not None:
        return kg, "kg"
    return None, None


def _carrier(flow_name: Any, flow_type: Any = "") -> str | None:
    name = _lc(flow_name)
    ft = _lc(flow_type)
    hay = f"{name} {ft}"
    # Most specific first.
    if "electric" in hay or "power" in hay:
        return "electricity"
    if "steam" in hay:
        return "steam"
    if "hydrogen" in hay:
        return "hydrogen"
    if "heat" in hay or "thermal" in hay:
        return "heat"
    # Generic same-carrier key for non-energy recycled materials/fuels, e.g. propane input/output.
    return _generic_carrier_key(flow_name)


def _is_energy_row(row: dict[str, Any]) -> bool:
    c = _carrier(row.get("flow_name"), row.get("flow_type"))
    if c in {"electricity", "steam", "hydrogen", "heat"}:
        return True
    return _unit_norm(row.get("unit")) in ENERGY_TO_MJ


def _is_supply_mode_candidate(row: dict[str, Any], balance_carriers: set[str] | None = None) -> bool:
    if _is_energy_row(row):
        return True
    c = _carrier(row.get("flow_name"), row.get("flow_type"))
    if c and balance_carriers and c in balance_carriers:
        return True
    text = _stage_text(row)
    return bool(c and _has_any(text, RECYCLED_BALANCE_NOTE_PATTERNS))


def _is_output(row: dict[str, Any]) -> bool:
    d = _lc(row.get("direction"))
    ft = _lc(row.get("flow_type"))
    name = _lc(row.get("flow_name"))
    return d == "output" or "co-product" in name or "coproduct" in name or "co_product" in ft


def _is_input(row: dict[str, Any]) -> bool:
    return _lc(row.get("direction")) == "input"


def _stage_text(row: dict[str, Any]) -> str:
    return " ".join([_lc(row.get("stage")), _lc(row.get("process_name")), _lc(row.get("notes")), _lc(row.get("flow_name"))])


def _row_local_text(row: dict[str, Any]) -> str:
    return " ".join([_lc(row.get("flow_name")), _lc(row.get("stage")), _lc(row.get("process_name"))])


def _row_supply_evidence_text(row: dict[str, Any]) -> str:
    return " ".join([_lc(row.get("flow_name")), _lc(row.get("stage")), _lc(row.get("process_name")), _lc(row.get("notes"))])


def _explicit_external_supply(row: dict[str, Any], carrier: str | None = None) -> bool:
    local = _row_supply_evidence_text(row)
    if carrier == "electricity" and _has_any(local, EXPLICIT_EXTERNAL_SUPPLY_PATTERNS):
        return True
    return False


def _explicit_internal_supply_evidence(row: dict[str, Any], carrier: str | None = None) -> bool:
    local = _row_supply_evidence_text(row)
    if carrier == "electricity":
        return _has_any(local, EXPLICIT_INTERNAL_ELECTRICITY_PATTERNS)
    return _has_any(local, INTERNAL_NOTE_PATTERNS)


def _cogeneration_electricity_without_internal_credit_evidence(row: dict[str, Any], carrier: str | None = None) -> bool:
    if carrier != "electricity":
        return False
    local = _row_supply_evidence_text(row)
    if not _has_any(local, COGENERATION_ELECTRICITY_PATTERNS):
        return False
    return not _has_any(local, STRONG_INTERNAL_OR_CREDIT_ELECTRICITY_PATTERNS)


def _has_any(text: str, patterns: list[str]) -> bool:
    return any(p in text for p in patterns)


def _run_llm_supply_mode_review(
    *,
    records: list[dict[str, Any]],
    product_name: str,
    functional_unit: str,
    semantic_plan: dict[str, Any],
    use_llm: bool,
) -> dict[str, Any]:
    if not use_llm or call_openai_compatible_chat is None:
        return {"used_llm": False, "error": "llm_not_requested_or_client_unavailable", "records": []}
    config = detect_openai_compatible_config() if detect_openai_compatible_config else None
    if not config or not getattr(config, "usable", False):
        return {"used_llm": False, "error": "llm_config_unusable", "records": []}

    sample = []
    for r in records:
        if _is_energy_row(r):
            sample.append({
                "record_id": r.get("record_id"),
                "stage": r.get("stage"),
                "flow_name": r.get("flow_name"),
                "flow_type": r.get("flow_type"),
                "direction": r.get("direction"),
                "amount": r.get("amount"),
                "unit": r.get("unit"),
                "process_name": r.get("process_name"),
                "notes": r.get("notes"),
            })
    if not sample:
        return {"used_llm": False, "error": "no_energy_rows", "records": []}

    system = (
        "You are an LCA foreground-system semantic planner. Classify energy and utility flows by supply mode. "
        "Do not invent numerical amounts. Return JSON only."
    )
    user = {
        "task": "Classify each energy/utility row's supply mode before database mapping.",
        "product_name": product_name,
        "functional_unit": functional_unit,
        "allowed_supply_modes": [
            "external_market_supply",
            "foreground_coproduct_offset",
            "process_integrated_energy",
            "foreground_internal_supply",
            "foreground_recycled_or_looped",
            "ambiguous_requires_assumption",
        ],
        "evidence_levels": [
            "explicit_row_or_note_evidence",
            "foreground_balance_evidence",
            "pathway_archetype_evidence",
            "weak_generic_assumption",
        ],
        "instructions": [
            "Use row notes, process stage, pathway/product family, and same-carrier input/output balance cues.",
            "For electricity input with electricity co-product output in the same foreground system, prefer foreground_coproduct_offset when plausible.",
            "For steam/heat in biomass gasification/FT or similar integrated fuel pathways, process_integrated_energy is plausible if stage/notes support it.",
            "For hydrogen noted as supplied internally, use foreground_internal_supply.",
            "If evidence is weak, mark ambiguous_requires_assumption rather than external by default.",
            "Every non-external decision must set assumption_required true unless directly supported by explicit row/note or balance evidence.",
        ],
        "rows": sample,
    }
    resp = call_openai_compatible_chat(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}],
        config=config,
        response_format_json=True,
    )
    data = resp.get("json") if isinstance(resp, dict) else None
    if not isinstance(data, dict):
        return {"used_llm": False, "error": (resp or {}).get("error") or "no_json", "records": []}
    records_out = data.get("records") or data.get("supply_mode_records") or []
    if not isinstance(records_out, list):
        records_out = []
    return {
        "used_llm": bool(resp.get("ok")),
        "llm_provider": ((resp.get("config") or {}).get("provider") if isinstance(resp, dict) else None),
        "llm_model": ((resp.get("config") or {}).get("model") if isinstance(resp, dict) else None),
        "error": resp.get("error") if isinstance(resp, dict) else None,
        "records": records_out,
    }


def _llm_record_index(llm_review: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for x in llm_review.get("records") or []:
        if isinstance(x, dict) and x.get("record_id"):
            out[str(x.get("record_id"))] = x
    return out


def _build_energy_balances(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build compatible same-carrier foreground balances.

    Despite the historical function name, this now covers:
      - energy carriers in MJ-equivalent units, e.g. electricity;
      - mass carriers in kg-equivalent units when an output row explicitly indicates recycle/recovery.

    Conservative guardrail: non-energy material/fuel balances are only applied when at least one
    output row has explicit recycle/internal-loop wording. This prevents unrelated outputs such as
    diesel co-products from offsetting upstream agricultural diesel use by name alone.
    """
    by_carrier: dict[str, dict[str, Any]] = {}
    output_recycle_evidence: dict[str, list[str]] = {}

    for r in records:
        c = _carrier(r.get("flow_name"), r.get("flow_type"))
        if not c:
            continue
        base_amount, base_unit = _base_amount_for_unit(r.get("amount"), r.get("unit"))
        if base_amount is None or base_unit is None:
            continue
        d = "output" if _is_output(r) else "input" if _is_input(r) else "other"
        if d not in {"input", "output"}:
            continue

        key = f"{c}|{base_unit}"
        slot = by_carrier.setdefault(key, {
            "carrier": c,
            "base_unit": base_unit,
            "input_amount": 0.0,
            "output_amount": 0.0,
            "input_record_ids": [],
            "output_record_ids": [],
            "evidence_record_ids": [],
        })
        if d == "input":
            slot["input_amount"] += base_amount
            slot["input_record_ids"].append(r.get("record_id"))
        else:
            slot["output_amount"] += base_amount
            slot["output_record_ids"].append(r.get("record_id"))
            evidence_text = _stage_text(r)
            # For non-energy material/fuel balances, require strict recycle/internal-loop
            # wording from the output row. Do not treat the generic word "co-product"
            # as recycle evidence, otherwise a diesel coproduct could incorrectly offset
            # upstream agricultural diesel.
            if _has_any(evidence_text, STRICT_RECYCLE_OUTPUT_EVIDENCE_PATTERNS):
                output_recycle_evidence.setdefault(key, []).append(str(r.get("record_id") or ""))

    balances = []
    for key, b in sorted(by_carrier.items()):
        if b["input_amount"] <= 0 or b["output_amount"] <= 0:
            continue
        base_unit = b.get("base_unit")
        carrier = b.get("carrier")
        is_energy_balance = base_unit == "MJ" and carrier in {"electricity", "heat", "steam", "hydrogen"}
        recycle_evidence_ids = [x for x in output_recycle_evidence.get(key, []) if x]
        if not is_energy_balance and not recycle_evidence_ids:
            continue

        b["net_external_input"] = max(0.0, b["input_amount"] - b["output_amount"])
        b["surplus_output"] = max(0.0, b["output_amount"] - b["input_amount"])
        b["input_amount_MJ"] = b["input_amount"] if base_unit == "MJ" else None
        b["output_amount_MJ"] = b["output_amount"] if base_unit == "MJ" else None
        b["net_external_input_MJ"] = b["net_external_input"] if base_unit == "MJ" else None
        b["surplus_output_MJ"] = b["surplus_output"] if base_unit == "MJ" else None
        b["input_amount_kg"] = b["input_amount"] if base_unit == "kg" else None
        b["output_amount_kg"] = b["output_amount"] if base_unit == "kg" else None
        b["net_external_input_kg"] = b["net_external_input"] if base_unit == "kg" else None
        b["surplus_output_kg"] = b["surplus_output"] if base_unit == "kg" else None
        b["treatment"] = "internal_offset_first_no_avoided_credit"
        b["balance_kind"] = "same_carrier_energy_balance" if is_energy_balance else "same_carrier_recycled_material_balance"
        b["evidence_record_ids"] = recycle_evidence_ids
        balances.append(b)
    return balances

def _classify_supply_mode(row: dict[str, Any], balances: list[dict[str, Any]], llm_by_id: dict[str, dict[str, Any]], product_name: str) -> dict[str, Any]:
    rid = str(row.get("record_id") or "")
    c = _carrier(row.get("flow_name"), row.get("flow_type"))
    text = _stage_text(row)
    direction = "output" if _is_output(row) else "input" if _is_input(row) else "other"
    llm = llm_by_id.get(rid) or {}

    mode = llm.get("supply_mode") if isinstance(llm, dict) else None
    confidence = llm.get("confidence") if isinstance(llm, dict) else None
    reason = llm.get("reason") or llm.get("supply_mode_reason") if isinstance(llm, dict) else None
    evidence = llm.get("evidence_level") if isinstance(llm, dict) else None

    if mode not in {
        "external_market_supply",
        "foreground_coproduct_offset",
        "process_integrated_energy",
        "foreground_internal_supply",
        "foreground_recycled_or_looped",
        "ambiguous_requires_assumption",
    }:
        mode = None

    # Rule layer can strengthen high-confidence structural cues. Electricity is
    # intentionally conservative: product/pathway words such as recycled or
    # secondary do not prove internally supplied power.
    balance = next((b for b in balances if b["carrier"] == c), None) if c else None
    if direction == "input" and _explicit_external_supply(row, c):
        mode = "external_market_supply"
        confidence = "high"
        evidence = "explicit_row_or_note_evidence"
        reason = "The row name/stage explicitly identifies external grid or purchased supply, so product-level recycled/internal wording must not exclude it from market mapping."
    elif direction == "input" and _cogeneration_electricity_without_internal_credit_evidence(row, c):
        mode = "external_market_supply"
        confidence = "medium"
        evidence = "cogeneration_energy_input_without_internal_credit_evidence"
        reason = "The row is a positive cogeneration/CHP electricity input, but does not provide strong internal-supply, export, avoided-electricity, or credit evidence; retained for market/background utility mapping instead of silently removing its burden."
    elif direction == "output" and c and balance:
        mode = "foreground_coproduct_offset"
        confidence = confidence or "high"
        evidence = evidence or "foreground_balance_evidence"
        reason = reason or f"Same-carrier {c} output is available for foreground internal offset or surplus reporting."
    elif direction == "input" and c and balance and (c == "electricity" or balance.get("balance_kind") in {"same_carrier_energy_balance", "same_carrier_recycled_material_balance"}):
        mode = "foreground_coproduct_offset" if balance.get("balance_kind") == "same_carrier_energy_balance" else "foreground_recycled_or_looped"
        confidence = confidence or "high"
        evidence = evidence or "foreground_balance_evidence"
        reason = reason or f"Input carrier {c} is paired with compatible foreground output/recycle evidence; net same-carrier balance is applied before market mapping."
    elif direction == "input" and _explicit_internal_supply_evidence(row, c):
        if c in {"hydrogen", "steam", "heat", "electricity"}:
            mode = "foreground_internal_supply" if c == "hydrogen" else "process_integrated_energy"
            confidence = confidence or "medium"
            evidence = evidence or "explicit_row_or_note_evidence"
            reason = reason or "Row notes/process text indicate internal, recycled, co-product, PSA, or integrated energy supply."
    elif direction == "input" and c in {"steam", "heat"} and _has_any(text, INTERNAL_STAGE_PATTERNS):
        mode = mode or "process_integrated_energy"
        confidence = confidence or "medium"
        evidence = evidence or "pathway_archetype_evidence"
        reason = reason or "Steam/heat occurs in an integrated fuel-conversion stage where process heat integration or onsite utility supply is commonly expected."
    elif direction == "input" and not mode:
        mode = "external_market_supply"
        confidence = "medium"
        evidence = "no_internal_evidence"
        reason = "No internal-supply, co-product balance, or pathway-archetype cue was found; retained as external market input."
    elif direction == "output" and not mode:
        mode = "foreground_output_not_market_input"
        confidence = "medium"
        evidence = "direction_output"
        reason = "Output row is not an external technosphere input."

    if mode == "ambiguous_requires_assumption":
        # In terminal automatic mode, apply LLM's best default if supplied; otherwise retain external to avoid silent removal.
        default_treatment = llm.get("default_treatment") if isinstance(llm, dict) else None
    else:
        default_treatment = None

    if mode == "foreground_coproduct_offset":
        action = "net_against_same_carrier_outputs_before_mapping" if direction == "input" else "available_for_internal_offset_or_surplus_reporting"
        assumption_required = True
        grade = "screening_lca_with_assumption"
    elif mode == "foreground_recycled_or_looped":
        action = "net_against_same_carrier_outputs_before_mapping" if direction == "input" and balance else "available_for_internal_offset_or_surplus_reporting"
        assumption_required = True
        grade = "screening_lca_with_assumption" if evidence in {"explicit_row_or_note_evidence", "foreground_balance_evidence"} else "diagnostic_lca_with_assumption"
    elif mode in {"process_integrated_energy", "foreground_internal_supply"}:
        action = "exclude_external_market_supply_as_foreground_internal_assumption"
        assumption_required = True
        grade = "screening_lca_with_assumption" if evidence in {"explicit_row_or_note_evidence", "foreground_balance_evidence"} else "diagnostic_lca_with_assumption"
    elif mode == "external_market_supply":
        action = "keep_external_market_supply"
        assumption_required = False
        grade = "none"
    else:
        action = default_treatment or "keep_external_market_supply_with_review_flag"
        assumption_required = True
        grade = "diagnostic_lca_with_assumption"

    return {
        "record_id": rid,
        "flow_name": row.get("flow_name"),
        "stage": row.get("stage"),
        "direction": row.get("direction"),
        "flow_type": row.get("flow_type"),
        "unit": row.get("unit"),
        "amount": row.get("amount"),
        "carrier": c,
        "supply_mode": mode,
        "supply_mode_confidence": confidence,
        "supply_mode_reason": reason,
        "evidence_level": evidence,
        "default_treatment": action,
        "assumption_required": assumption_required,
        "result_grade_effect": grade,
        "requires_user_review_later": bool(assumption_required),
        "llm_suggested": bool(llm),
        "llm_record": llm if llm else None,
    }


def _apply_adjustments(records: list[dict[str, Any]], plan_records: list[dict[str, Any]], balances: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_id = {str(x.get("record_id")): x for x in plan_records}
    remaining_offset_base = {f"{b['carrier']}|{b.get('base_unit')}": min(float(b.get("input_amount") or 0.0), float(b.get("output_amount") or 0.0)) for b in balances}
    adjusted: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []

    for row0 in records:
        row = dict(row0)
        rid = str(row.get("record_id") or "")
        plan = by_id.get(rid) or {}
        carrier = plan.get("carrier")
        old_amount = _float(row.get("amount"))
        old_unit = row.get("unit")
        new_amount = old_amount
        action = "none"
        note = None
        offset_used_mj = 0.0
        offset_used_kg = 0.0

        if old_amount is not None and plan.get("default_treatment") == "exclude_external_market_supply_as_foreground_internal_assumption":
            new_amount = 0.0
            action = "set_external_amount_to_zero_internal_supply_assumption"
            note = "External market supply excluded because supply-mode planner classified this row as internally supplied/integrated foreground energy."
        elif old_amount is not None and plan.get("default_treatment") == "net_against_same_carrier_outputs_before_mapping" and carrier:
            base_amount, base_unit = _base_amount_for_unit(old_amount, old_unit)
            if base_amount is not None and base_unit is not None:
                offset_key = f"{carrier}|{base_unit}"
                use = min(base_amount, remaining_offset_base.get(offset_key, 0.0))
                remaining_offset_base[offset_key] = max(0.0, remaining_offset_base.get(offset_key, 0.0) - use)
                new_base_amount = max(0.0, base_amount - use)
                if new_base_amount < 1e-12:
                    new_base_amount = 0.0
                if base_unit == "MJ":
                    unit_factor = ENERGY_TO_MJ.get(_unit_norm(old_unit), 1.0)
                    new_amount = new_base_amount / unit_factor
                    offset_used_mj = use
                elif base_unit == "kg":
                    unit_factor = MASS_TO_KG.get(_unit_norm(old_unit), 1.0)
                    new_amount = new_base_amount / unit_factor
                    offset_used_kg = use
                action = "netted_same_carrier_foreground_output"
                note = f"Reduced external {carrier} input by {use:g} {base_unit} using foreground same-carrier output/recycle evidence; no avoided-product credit applied."

        if new_amount is not None and old_amount is not None and abs(new_amount - old_amount) > 1e-15:
            row["amount"] = f"{new_amount:.12g}"
            old_notes = _clean(row.get("notes"))
            row["notes"] = (old_notes + "; " if old_notes else "") + f"Supply-mode adjusted from {old_amount:g} {old_unit} to {new_amount:g} {old_unit}. {note or ''}".strip()

        md = _parse_metadata(row)
        md["supply_mode_planning"] = {
            "record_id": rid,
            "supply_mode": plan.get("supply_mode"),
            "supply_mode_confidence": plan.get("supply_mode_confidence"),
            "evidence_level": plan.get("evidence_level"),
            "default_treatment": plan.get("default_treatment"),
            "assumption_required": plan.get("assumption_required"),
            "result_grade_effect": plan.get("result_grade_effect"),
            "requires_user_review_later": plan.get("requires_user_review_later"),
            "reason": plan.get("supply_mode_reason"),
            "adjustment_action": action,
            "old_amount": old_amount,
            "old_unit": old_unit,
            "new_amount": new_amount,
            "offset_used_MJ": offset_used_mj,
            "offset_used_kg": offset_used_kg,
        }
        _set_metadata(row, md)
        adjusted.append(row)
        if action != "none":
            actions.append(md["supply_mode_planning"])

    return adjusted, actions


def build_supply_mode_plan(
    *,
    input_csv: Path,
    output_csv: Path,
    output_plan: Path,
    semantic_plan_path: Path | None = None,
    foreground_graph_path: Path | None = None,
    product_name: str = "",
    functional_unit: str = "",
    use_llm: bool = False,
) -> dict[str, Any]:
    records, fields = _read_csv(input_csv)
    semantic_plan = _read_json(semantic_plan_path)
    foreground_graph = _read_json(foreground_graph_path)
    balances = _build_energy_balances(records)
    llm_review = _run_llm_supply_mode_review(records=records, product_name=product_name, functional_unit=functional_unit, semantic_plan=semantic_plan, use_llm=use_llm)
    llm_by_id = _llm_record_index(llm_review)
    balance_carriers = {str(b.get("carrier")) for b in balances if b.get("carrier")}
    plan_records = [_classify_supply_mode(r, balances, llm_by_id, product_name) for r in records if _is_supply_mode_candidate(r, balance_carriers)]
    adjusted_rows, adjustment_actions = _apply_adjustments(records, plan_records, balances)

    assumptions = [r for r in plan_records if r.get("assumption_required")]
    plan = {
        "schema_version": "foreground_supply_mode_plan_v1",
        "planner_backend": "llm_guided_rule_validated_supply_mode_v1",
        "product_name": product_name,
        "functional_unit": functional_unit,
        "input_csv": str(input_csv),
        "output_csv": str(output_csv),
        "semantic_plan_path": str(semantic_plan_path) if semantic_plan_path else None,
        "foreground_graph_path": str(foreground_graph_path) if foreground_graph_path else None,
        "llm_review": llm_review,
        "energy_balances": balances,
        "records": plan_records,
        "adjustment_actions": adjustment_actions,
        "assumption_count": len(assumptions),
        "result_class_effect": "screening_lca_with_assumption" if assumptions else "verified_lca",
        "policy": {
            "internal_offset_rule": "Same-carrier energy outputs are first netted against same-carrier foreground inputs before external market mapping; surplus is recorded but not credited unless a later system-expansion policy is enabled.",
            "internal_supply_rule": "Energy/utility inputs classified by LLM and rule validation as process-integrated or internally supplied are excluded from external market supply and recorded as explicit foreground assumptions.",
            "audit_rule": "All non-external supply-mode treatments remain auditable and marked as assumptions for later human-in-the-loop confirmation.",
        },
    }
    _write_csv(output_csv, adjusted_rows, fields)
    _write_json(output_plan, plan)
    return plan


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan foreground supply modes and apply internal energy balance before mapping.")
    ap.add_argument("--input", required=True, help="Normalized LCI CSV before supply-mode adjustment.")
    ap.add_argument("--output", required=True, help="Adjusted normalized LCI CSV for downstream mapping/BW2.")
    ap.add_argument("--plan", required=True, help="Supply-mode plan JSON audit output.")
    ap.add_argument("--semantic-plan")
    ap.add_argument("--foreground-graph")
    ap.add_argument("--product-name", default="")
    ap.add_argument("--functional-unit", default="")
    ap.add_argument("--use-llm", action="store_true")
    args = ap.parse_args()

    plan = build_supply_mode_plan(
        input_csv=Path(args.input),
        output_csv=Path(args.output),
        output_plan=Path(args.plan),
        semantic_plan_path=Path(args.semantic_plan) if args.semantic_plan else None,
        foreground_graph_path=Path(args.foreground_graph) if args.foreground_graph else None,
        product_name=args.product_name,
        functional_unit=args.functional_unit,
        use_llm=args.use_llm,
    )
    print("Foreground supply-mode planning complete")
    print("  output_csv:", args.output)
    print("  plan_json:", args.plan)
    print("  energy_balances:", len(plan.get("energy_balances") or []))
    print("  adjustment_actions:", len(plan.get("adjustment_actions") or []))
    print("  assumption_count:", plan.get("assumption_count"))
    print("  result_class_effect:", plan.get("result_class_effect"))
    for a in plan.get("adjustment_actions") or []:
        print("  -", a.get("record_id"), "|", a.get("supply_mode"), "|", a.get("adjustment_action"), "|", a.get("old_amount"), a.get("old_unit"), "->", a.get("new_amount"), a.get("old_unit"))


if __name__ == "__main__":
    main()

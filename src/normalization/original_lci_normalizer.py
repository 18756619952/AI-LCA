"""Normalize mixed-basis original LCI tables to a target functional unit.

This module is intentionally placed before mapping/Brightway2. It converts records such as
``g/kg feedstock`` or ``kWh/MJ intermediate`` into simple per-functional-unit records such as
``g`` or ``kWh`` with ``source_basis`` equal to the requested functional unit.

Design principles
-----------------
1. LLM/table extraction may identify stages, directions and units, but numeric conversion is
   deterministic and auditable.
2. This normalizer is product-agnostic. It uses a small conversion graph constructed from
   product-output and intermediate/input records. Additional product systems are supported by
   adding relation rows or explicit relations, not by adding product-specific branches.
3. If a required basis cannot be resolved, the record is not silently converted; it is either
   kept with a warning or raises in strict mode.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass
class NormalizationIssue:
    severity: str  # info | warning | error
    record_id: Optional[str]
    flow_name: Optional[str]
    message: str


@dataclass
class ConversionRelation:
    """A relation expressing denominator basis per target functional unit.

    Example:
        target_product = "final product", target unit = MJ
        Product output row: 0.562 MJ/MJ intermediate
        => 1 MJ final product requires 1 / 0.562 = 1.779 MJ intermediate
        relation: basis="MJ intermediate", amount_per_fu=1.779

        Feedstock row: 0.13 kg/MJ intermediate
        and MJ intermediate per FU = 1.779
        => kg feedstock per FU = 0.13 * 1.779 = 0.231 kg feedstock/FU
    """

    basis: str
    amount_per_fu: float
    evidence_record_id: Optional[str] = None
    evidence_flow_name: Optional[str] = None
    explanation: str = ""


@dataclass
class NormalizationReport:
    target_functional_unit: str
    target_amount: float
    target_unit: str
    target_product: str
    records_in: int
    records_out: int
    conversion_relations: List[ConversionRelation] = field(default_factory=list)
    issues: List[NormalizationIssue] = field(default_factory=list)
    normalized_records: int = 0
    passthrough_records: int = 0
    failed_records: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data


# -----------------------------
# Generic parsing helpers
# -----------------------------

_UNIT_ALIASES = {
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "mg": "mg",
    "mj": "MJ",
    "megajoule": "MJ",
    "megajoules": "MJ",
    "kwh": "kWh",
    "kw h": "kWh",
    "tkm": "tkm",
    "ton kilometer": "tkm",
    "ton-kilometer": "tkm",
    "tonne kilometer": "tkm",
    "mile": "mile",
    "miles": "mile",
}


def _norm_text(value: Any) -> str:
    return str(value or "").strip()


def _norm_name(value: Any) -> str:
    text = _norm_text(value).lower()
    text = text.replace("₂", "2").replace("₂", "2").replace("⁻", "-")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        val = float(text)
        if math.isfinite(val):
            return val
        return None
    except ValueError:
        return None


def _canonical_unit(unit: str) -> str:
    u = _norm_text(unit)
    key = _norm_name(u)
    return _UNIT_ALIASES.get(key, u)


def parse_functional_unit(functional_unit: str) -> Tuple[float, str, str]:
    """Parse strings like '1 MJ final product'."""
    text = _norm_text(functional_unit)
    m = re.match(r"^\s*([0-9]*\.?[0-9]+)\s+([A-Za-z]+)\s+(.+?)\s*$", text)
    if not m:
        raise ValueError(
            f"Could not parse functional unit {functional_unit!r}; expected e.g. '1 MJ final product'."
        )
    amount = float(m.group(1))
    unit = _canonical_unit(m.group(2))
    product = m.group(3).strip()
    return amount, unit, product


def parse_compound_unit(unit: str) -> Tuple[str, Optional[str]]:
    """Return numerator unit and denominator basis.

    Examples:
        'g/kg feedstock' -> ('g', 'kg feedstock')
        'MJ/MJ intermediate' -> ('MJ', 'MJ intermediate')
        'kWh/MJ intermediate' -> ('kWh', 'MJ intermediate')
        'g' -> ('g', None)
    """
    raw = _norm_text(unit)
    if "/" not in raw:
        return _canonical_unit(raw), None
    numerator, denominator = raw.split("/", 1)
    return _canonical_unit(numerator.strip()), denominator.strip()


def canonical_basis(basis: str) -> str:
    """Canonicalize denominator basis like 'kg feedstock' or 'MJ intermediate'."""
    text = _norm_text(basis)
    if not text:
        return text
    parts = text.split(None, 1)
    if len(parts) == 1:
        return _canonical_unit(parts[0])
    return f"{_canonical_unit(parts[0])} {parts[1].strip()}"


def basis_matches(a: str, b: str) -> bool:
    return _norm_name(canonical_basis(a)) == _norm_name(canonical_basis(b))


def product_name_matches(flow_name: str, product_name: str) -> bool:
    f = _norm_name(flow_name)
    p = _norm_name(product_name)
    if not f or not p:
        return False
    return f == p or p in f or f in p


def unit_matches(a: str, b: str) -> bool:
    return _canonical_unit(a).lower() == _canonical_unit(b).lower()


# -----------------------------
# CSV I/O
# -----------------------------

_DEFAULT_COLUMNS = [
    "stage",
    "flow_name",
    "flow_type",
    "direction",
    "amount",
    "unit",
    "process_name",
    "notes",
    "source_basis",
]


def read_csv_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        records = []
        for idx, row in enumerate(reader, start=1):
            rec = {k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
            rec.setdefault("record_id", f"row_{idx}")
            # Preserve existing row IDs if supplied; otherwise align with pipeline convention.
            if not rec.get("record_id"):
                rec["record_id"] = f"row_{idx}"
            records.append(rec)
        return records


def write_csv_records(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(_DEFAULT_COLUMNS)
    extra_columns: List[str] = []
    for rec in records:
        for key in rec:
            if key not in columns and key not in extra_columns:
                extra_columns.append(key)
    fieldnames = columns + extra_columns
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)


# -----------------------------
# Conversion graph inference
# -----------------------------


def infer_conversion_relations(
    records: List[Dict[str, Any]],
    *,
    target_functional_unit: str,
    issues: List[NormalizationIssue],
) -> Tuple[float, str, str, Dict[str, ConversionRelation]]:
    target_amount, target_unit, target_product = parse_functional_unit(target_functional_unit)
    relations: Dict[str, ConversionRelation] = {}

    # The target basis itself is 1 per FU, e.g. 'MJ final product' -> 1.0 for FU=1 MJ final product.
    target_basis = canonical_basis(f"{target_unit} {target_product}")
    relations[_norm_name(target_basis)] = ConversionRelation(
        basis=target_basis,
        amount_per_fu=target_amount,
        explanation="Target functional unit basis.",
    )

    # 1) Find target product output rows like final product = 0.562 MJ/MJ intermediate.
    # This gives the denominator basis needed per functional unit.
    for rec in records:
        flow_name = _norm_text(rec.get("flow_name"))
        direction = _norm_name(rec.get("direction"))
        flow_type = _norm_name(rec.get("flow_type"))
        if direction != "output" and flow_type != "product":
            continue
        if not product_name_matches(flow_name, target_product):
            continue
        amount = _parse_float(rec.get("amount"))
        numerator_unit, denominator_basis = parse_compound_unit(_norm_text(rec.get("unit")))
        if amount is None or amount == 0 or not denominator_basis:
            continue
        if not unit_matches(numerator_unit, target_unit):
            continue
        denom = canonical_basis(denominator_basis)
        # If 0.562 MJ final product per MJ intermediate, then target_amount final product needs target_amount/0.562 MJ intermediate.
        amount_per_fu = target_amount / amount
        relations[_norm_name(denom)] = ConversionRelation(
            basis=denom,
            amount_per_fu=amount_per_fu,
            evidence_record_id=rec.get("record_id"),
            evidence_flow_name=flow_name,
            explanation=(
                f"Derived from target product output: {amount} {numerator_unit}/{denom}; "
                f"{target_amount} {target_unit} {target_product} requires {amount_per_fu:g} {denom}."
            ),
        )
        issues.append(
            NormalizationIssue(
                severity="info",
                record_id=rec.get("record_id"),
                flow_name=flow_name,
                message=f"Detected target product relation: {denom} per FU = {amount_per_fu:g}.",
            )
        )

    # 2) Propagate one-step relations: rows like feedstock = 0.13 kg/MJ intermediate.
    # If MJ intermediate per FU is known, then kg feedstock per FU is known.
    changed = True
    max_passes = 10
    passes = 0
    while changed and passes < max_passes:
        changed = False
        passes += 1
        for rec in records:
            amount = _parse_float(rec.get("amount"))
            if amount is None:
                continue
            numerator_unit, denominator_basis = parse_compound_unit(_norm_text(rec.get("unit")))
            if not denominator_basis:
                continue
            denom_key = _norm_name(canonical_basis(denominator_basis))
            if denom_key not in relations:
                continue

            flow_name = _norm_text(rec.get("flow_name"))
            if not flow_name:
                continue

            # A row can define a new basis when its numerator is an amount of the flow per a known denominator.
            # Example: flow=Feedstock, unit=kg/MJ intermediate -> basis='kg feedstock'.
            new_basis = canonical_basis(f"{numerator_unit} {flow_name}")
            new_key = _norm_name(new_basis)
            if new_key in relations:
                continue

            amount_per_fu = amount * relations[denom_key].amount_per_fu
            relations[new_key] = ConversionRelation(
                basis=new_basis,
                amount_per_fu=amount_per_fu,
                evidence_record_id=rec.get("record_id"),
                evidence_flow_name=flow_name,
                explanation=(
                    f"Derived from relation row: {amount} {numerator_unit}/{canonical_basis(denominator_basis)} "
                    f"and {relations[denom_key].amount_per_fu:g} {canonical_basis(denominator_basis)} per FU."
                ),
            )
            changed = True
            issues.append(
                NormalizationIssue(
                    severity="info",
                    record_id=rec.get("record_id"),
                    flow_name=flow_name,
                    message=f"Derived basis relation: {new_basis} per FU = {amount_per_fu:g}.",
                )
            )

    return target_amount, target_unit, target_product, relations


# -----------------------------
# Record normalization
# -----------------------------


def _format_number(value: float) -> str:
    # Keep enough precision for LCA inputs but avoid ugly repr when possible.
    return f"{value:.12g}"


def normalize_records(
    records: List[Dict[str, Any]],
    *,
    target_functional_unit: str,
    strict: bool = False,
    keep_outputs: bool = True,
) -> Tuple[List[Dict[str, Any]], NormalizationReport]:
    issues: List[NormalizationIssue] = []
    target_amount, target_unit, target_product, relations = infer_conversion_relations(
        records,
        target_functional_unit=target_functional_unit,
        issues=issues,
    )

    out: List[Dict[str, Any]] = []
    normalized_count = 0
    passthrough_count = 0
    failed_count = 0

    target_source_basis = f"{target_amount:g} {target_unit} {target_product}"

    for idx, rec in enumerate(records, start=1):
        new = dict(rec)
        new.setdefault("record_id", rec.get("record_id") or f"row_{idx}")
        flow_name = _norm_text(new.get("flow_name"))
        direction_norm = _norm_name(new.get("direction"))
        flow_type_norm = _norm_name(new.get("flow_type"))
        amount = _parse_float(new.get("amount"))
        unit = _norm_text(new.get("unit"))
        numerator_unit, denominator_basis = parse_compound_unit(unit)

        # Preserve raw values for audit; current CSV loader will ignore these extras unless it knows them.
        new["raw_amount"] = new.get("amount", "")
        new["raw_unit"] = unit
        new["raw_source_basis"] = new.get("source_basis", "")
        new["target_functional_unit"] = target_source_basis

        if amount is None:
            failed_count += 1
            new["normalization_status"] = "failed"
            new["normalization_reason"] = "amount_not_numeric"
            issues.append(NormalizationIssue("error", new.get("record_id"), flow_name, "Amount is not numeric."))
            if strict:
                raise ValueError(f"Amount is not numeric for record {new.get('record_id')} {flow_name!r}")
            out.append(new)
            continue

        # Drop product/co-product outputs from technosphere later, but normalize amounts for audit if possible.
        # keep_outputs=True means keep them in the CSV so system_boundary_policy can audit them.
        if direction_norm == "output" or flow_type_norm in {"product", "co product", "co_product", "coproduct"}:
            if not keep_outputs:
                continue

        if denominator_basis:
            denom = canonical_basis(denominator_basis)
            rel = relations.get(_norm_name(denom))
            if rel is None:
                failed_count += 1
                new["normalization_status"] = "failed"
                new["normalization_reason"] = f"missing_conversion_relation_for_basis:{denom}"
                issues.append(
                    NormalizationIssue(
                        "error" if strict else "warning",
                        new.get("record_id"),
                        flow_name,
                        f"Missing conversion relation for denominator basis {denom!r}; record kept unnormalized.",
                    )
                )
                if strict:
                    raise ValueError(
                        f"Missing conversion relation for denominator basis {denom!r} in record "
                        f"{new.get('record_id')} {flow_name!r}."
                    )
                out.append(new)
                continue

            normalized_amount = amount * rel.amount_per_fu
            new["amount"] = _format_number(normalized_amount)
            new["unit"] = numerator_unit
            new["source_basis"] = target_source_basis
            new["normalization_status"] = "normalized"
            new["normalization_method"] = "compound_unit_basis_conversion"
            new["normalization_factor"] = _format_number(rel.amount_per_fu)
            new["normalization_basis"] = denom
            new["normalization_relation_evidence_record_id"] = rel.evidence_record_id or ""
            new["normalization_relation_evidence_flow_name"] = rel.evidence_flow_name or ""
            new["normalization_reason"] = rel.explanation
            normalized_count += 1
        else:
            # Already simple unit. Treat as per FU if source_basis already matches or is empty.
            new["unit"] = _canonical_unit(unit)
            if not new.get("source_basis") or _norm_name(new.get("source_basis")) in {
                _norm_name(target_source_basis),
                _norm_name(target_product),
            }:
                new["source_basis"] = target_source_basis
            new["normalization_status"] = "passthrough"
            new["normalization_method"] = "already_simple_unit"
            new["normalization_factor"] = "1"
            new["normalization_reason"] = "Record has a simple unit and is assumed to be already on the target basis."
            passthrough_count += 1

        out.append(new)

    report = NormalizationReport(
        target_functional_unit=target_source_basis,
        target_amount=target_amount,
        target_unit=target_unit,
        target_product=target_product,
        records_in=len(records),
        records_out=len(out),
        conversion_relations=list(relations.values()),
        issues=issues,
        normalized_records=normalized_count,
        passthrough_records=passthrough_count,
        failed_records=failed_count,
    )
    return out, report


def normalize_csv_file(
    input_csv: Path,
    output_csv: Path,
    *,
    target_functional_unit: str,
    report_json: Optional[Path] = None,
    strict: bool = False,
    keep_outputs: bool = True,
) -> NormalizationReport:
    records = read_csv_records(input_csv)
    normalized, report = normalize_records(
        records,
        target_functional_unit=target_functional_unit,
        strict=strict,
        keep_outputs=keep_outputs,
    )
    write_csv_records(output_csv, normalized)
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return report


__all__ = [
    "NormalizationIssue",
    "ConversionRelation",
    "NormalizationReport",
    "normalize_records",
    "normalize_csv_file",
    "parse_functional_unit",
    "parse_compound_unit",
]

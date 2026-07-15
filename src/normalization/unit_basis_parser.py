"""Unit and basis parsing helpers for generic LCI normalization."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, Tuple
import re


@dataclass
class ParsedFunctionalUnit:
    amount: float
    unit: str
    product: str
    node: str
    raw: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedUnit:
    raw_unit: str
    numerator_unit: str
    denominator_basis: Optional[str]
    is_ratio: bool
    normalized_output_unit: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


UNIT_ALIASES = {
    "kilogram": "kg",
    "kilograms": "kg",
    "kg": "kg",
    "gram": "g",
    "grams": "g",
    "g": "g",
    "mj": "MJ",
    "megajoule": "MJ",
    "megajoules": "MJ",
    "kwh": "kWh",
    "kilowatt-hour": "kWh",
    "kilowatt hour": "kWh",
    "m3": "cubic meter",
    "cubic meter": "cubic meter",
    "cubic metre": "cubic meter",
    "mile": "mile",
    "miles": "mile",
    "ton-mile": "ton-mile",
    "ton mile": "ton-mile",
    "tkm": "ton-kilometer",
    "ton-km": "ton-kilometer",
}


def normalize_unit_name(text: str) -> str:
    if text is None:
        return ""
    s = str(text).strip()
    s = " ".join(s.split())
    return UNIT_ALIASES.get(s.lower(), s)


def parse_functional_unit(functional_unit: str) -> ParsedFunctionalUnit:
    raw = functional_unit or "1 unit product"
    text = str(raw).strip()
    m = re.match(r"^\s*([0-9]*\.?[0-9]+)\s+([^\s]+)\s+(.+?)\s*$", text)
    if m:
        amount = float(m.group(1))
        unit = normalize_unit_name(m.group(2))
        product = m.group(3).strip()
    else:
        # Fallback: assume amount 1 and split first token as unit.
        parts = text.split(maxsplit=1)
        amount = 1.0
        if len(parts) == 2:
            unit = normalize_unit_name(parts[0])
            product = parts[1]
        else:
            unit = "unit"
            product = text
    node = f"{unit} {product}".strip()
    return ParsedFunctionalUnit(amount=amount, unit=unit, product=product, node=node, raw=raw)


def parse_ratio_unit(raw_unit: str) -> ParsedUnit:
    """Parse units such as 'g/kg feedstock' or 'MJ/MJ intermediate'.

    The denominator basis is returned as a graph node, e.g. 'kg feedstock'.
    """
    unit = str(raw_unit or "").strip()
    if "/" not in unit:
        out_unit = normalize_unit_name(unit)
        return ParsedUnit(
            raw_unit=unit,
            numerator_unit=out_unit,
            denominator_basis=None,
            is_ratio=False,
            normalized_output_unit=out_unit,
        )
    numerator, denominator = unit.split("/", 1)
    numerator = normalize_unit_name(numerator.strip())
    denominator = denominator.strip()
    denom_parts = denominator.split(maxsplit=1)
    if denom_parts:
        denom_unit = normalize_unit_name(denom_parts[0])
        denom_product = denom_parts[1].strip() if len(denom_parts) > 1 else ""
        denom_basis = f"{denom_unit} {denom_product}".strip()
    else:
        denom_basis = denominator
    return ParsedUnit(
        raw_unit=unit,
        numerator_unit=numerator,
        denominator_basis=denom_basis,
        is_ratio=True,
        normalized_output_unit=numerator,
    )


def record_node_from_amount_unit_flow(amount: float, unit: str, flow_name: str) -> str:
    parsed = parse_ratio_unit(unit)
    return f"{parsed.numerator_unit} {str(flow_name).strip()}".strip()

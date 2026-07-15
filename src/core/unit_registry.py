from __future__ import annotations

"""Central unit registry for LLM-LCA.

Single deterministic source for:
- unit spelling normalization
- physical dimensions
- same-dimension conversion factors
- simple ratio-unit validation support

No flow-name-specific logic belongs here.
"""

import math
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class UnitInfo:
    canonical: str
    dimension: str
    to_base_factor: float | None = None
    base_unit: str | None = None
    aliases: tuple[str, ...] = ()


def _norm_text(x: Any) -> str:
    s = str(x or "").strip().lower()
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("·", "*").replace("×", "*")
    s = s.replace("²", "^2").replace("³", "^3")
    s = re.sub(r"\s+", " ", s)
    return s


def compact_unit(x: Any) -> str:
    return _norm_text(x).replace(" ", "")


_UNIT_TABLE: dict[str, UnitInfo] = {
    # mass, base kg
    "kg": UnitInfo("kg", "mass", 1.0, "kg", ("kilogram", "kilograms")),
    "g": UnitInfo("g", "mass", 0.001, "kg", ("gram", "grams")),
    "mg": UnitInfo("mg", "mass", 1e-6, "kg", ("milligram", "milligrams")),
    "t": UnitInfo("t", "mass", 1000.0, "kg", ("tonne", "tonnes", "metric ton", "metric tons")),
    "ton": UnitInfo("ton", "mass", 1000.0, "kg", ("tons",)),

    # energy, base MJ
    "mj": UnitInfo("mj", "energy", 1.0, "mj", ("megajoule", "megajoules")),
    "kj": UnitInfo("kj", "energy", 0.001, "mj", ("kilojoule", "kilojoules")),
    "gj": UnitInfo("gj", "energy", 1000.0, "mj", ("gigajoule", "gigajoules")),
    "kwh": UnitInfo("kwh", "energy", 3.6, "mj", ("kilowatt hour", "kilowatt-hour", "kilowatt hours", "kilowatt-hours")),
    "mwh": UnitInfo("mwh", "energy", 3600.0, "mj", ("megawatt hour", "megawatt-hour", "megawatt hours", "megawatt-hours")),
    "wh": UnitInfo("wh", "energy", 0.0036, "mj", ("watt hour", "watt-hour")),
    "btu": UnitInfo("btu", "energy", 0.00105505585262, "mj", ("british thermal unit", "british thermal units")),
    "mmbtu": UnitInfo("mmbtu", "energy", 1055.05585262, "mj", ("MMBtu", "million btu", "million british thermal units")),

    # volume, base m3
    "m3": UnitInfo("m3", "volume", 1.0, "m3", ("m^3", "cubic meter", "cubic meters", "cubic metre", "cubic metres")),
    # Normal cubic meters are volume-like, but reference-state alignment must
    # remain an explicit reviewed assumption rather than a silent identity.
    "nm3": UnitInfo("nm3", "volume", None, "m3", ("nm^3", "normal cubic meter", "normal cubic meters", "normal cubic metre", "normal cubic metres")),
    "l": UnitInfo("l", "volume", 0.001, "m3", ("liter", "liters", "litre", "litres", "L")),
    "ml": UnitInfo("ml", "volume", 1e-6, "m3", ("milliliter", "milliliters", "millilitre", "millilitres")),

    # area, base m2
    "m2": UnitInfo("m2", "area", 1.0, "m2", ("m^2", "square meter", "square meters", "square metre", "square metres")),
    "ha": UnitInfo("ha", "area", 10000.0, "m2", ("hectare", "hectares")),
    "acre": UnitInfo("acre", "area", 4046.8564224, "m2", ("acres",)),

    # distance, base km
    "km": UnitInfo("km", "distance", 1.0, "km", ("kilometer", "kilometers", "kilometre", "kilometres")),
    "m": UnitInfo("m", "distance", 0.001, "km", ("meter", "meters", "metre", "metres")),

    # transport service, base t*km
    "t*km": UnitInfo("t*km", "transport_service", 1.0, "t*km", (
        "tkm", "t km", "t-km", "t.km",
        "ton kilometer", "ton kilometers", "ton kilometre", "ton kilometres",
        "ton-kilometer", "ton-kilometers", "ton-kilometre", "ton-kilometres",
        "ton-km", "ton km", "ton.km",
        "tonne kilometer", "tonne kilometers", "tonne kilometre", "tonne kilometres",
        "tonne-kilometer", "tonne-kilometers", "tonne-kilometre", "tonne-kilometres",
        "tonne-km", "tonne km", "tonne.km",
    )),

    # count, base unit. "p" is treated as a count alias, not automatically as person.
    "unit": UnitInfo("unit", "count_or_unknown", 1.0, "unit", ("units", "count", "counts")),
    "p": UnitInfo("p", "count_or_unknown", 1.0, "unit", ("piece", "pieces", "item", "items", "plant", "plants", "pcs")),

    # time, base hour
    "h": UnitInfo("h", "time", 1.0, "h", ("hour", "hours", "hr")),
    "day": UnitInfo("day", "time", 24.0, "h", ("days", "d")),
    "year": UnitInfo("year", "time", 8760.0, "h", ("years", "yr", "a")),

    # money: dimension recognized, no deterministic cross-currency conversion
    "usd": UnitInfo("usd", "money", None, None, ("us dollar", "us dollars", "$")),
    "eur": UnitInfo("eur", "money", None, None, ("euro", "euros")),
    "cny": UnitInfo("cny", "money", None, None, ("rmb", "yuan")),
}

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for canonical, info in _UNIT_TABLE.items():
    keys = {canonical, *info.aliases}
    for key in keys:
        k = _norm_text(key)
        _ALIAS_TO_CANONICAL[k] = canonical
        _ALIAS_TO_CANONICAL[k.replace(" ", "")] = canonical


def canonical_unit(unit: Any) -> str:
    s = _norm_text(unit)
    if not s:
        return ""
    if s in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[s]
    c = s.replace(" ", "")
    if c in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[c]
    c = c.replace("m^2", "m2").replace("m^3", "m3")
    if c in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[c]
    return s


def unit_info(unit: Any) -> UnitInfo | None:
    return _UNIT_TABLE.get(canonical_unit(unit))


def unit_dimension(unit: Any) -> str:
    if unit is None or str(unit).strip() == "":
        return "count_or_unknown"
    cu = canonical_unit(unit)
    info = _UNIT_TABLE.get(cu)
    if info:
        return info.dimension
    raw = _norm_text(unit)
    compact = compact_unit(unit)
    if "/" in raw or "^-1" in compact or "-1" in compact:
        return "ratio_or_parameter"
    return "unknown"


def deterministic_unit_factor(from_unit: Any, to_unit: Any) -> float | None:
    """Return factor to multiply an amount in from_unit into to_unit."""
    src = canonical_unit(from_unit)
    dst = canonical_unit(to_unit)
    if not src or not dst:
        return None
    if src == dst:
        return 1.0

    s_info = _UNIT_TABLE.get(src)
    d_info = _UNIT_TABLE.get(dst)
    if not s_info or not d_info:
        return None
    if s_info.dimension != d_info.dimension:
        return None
    if s_info.to_base_factor is None or d_info.to_base_factor is None:
        return None
    if s_info.base_unit != d_info.base_unit:
        return None
    return s_info.to_base_factor / d_info.to_base_factor


def unit_family(unit: Any) -> dict[str, Any]:
    cu = canonical_unit(unit)
    info = _UNIT_TABLE.get(cu)
    return {
        "input": unit,
        "canonical": cu,
        "dimension": info.dimension if info else unit_dimension(unit),
        "base_unit": info.base_unit if info else None,
        "to_base_factor": info.to_base_factor if info else None,
    }


def validate_same_dimension_parameter(
    *,
    value: float,
    parameter_unit: Any,
    from_unit: Any,
    to_unit: Any,
) -> dict[str, Any] | None:
    if value is None or not math.isfinite(float(value)) or float(value) <= 0:
        return None

    src = canonical_unit(from_unit)
    dst = canonical_unit(to_unit)
    src_dim = unit_dimension(src)
    dst_dim = unit_dimension(dst)

    if src_dim != dst_dim or src_dim in {"unknown", "ratio_or_parameter"}:
        return None

    unit_compact = compact_unit(parameter_unit)
    src_c = compact_unit(src)
    dst_c = compact_unit(dst)

    if unit_compact in {f"{dst_c}/{src_c}", f"{dst_c}per{src_c}"}:
        return {
            "factor": float(value),
            "operation": "multiply_by_same_dimension_unit_factor",
            "relation_type": "physical_unit_conversion",
        }

    if unit_compact in {f"{src_c}/{dst_c}", f"{src_c}per{dst_c}"}:
        return {
            "factor": 1.0 / float(value),
            "operation": "divide_by_same_dimension_unit_factor",
            "relation_type": "physical_unit_conversion",
        }

    return None


def is_known_unit(unit: Any) -> bool:
    return canonical_unit(unit) in _UNIT_TABLE

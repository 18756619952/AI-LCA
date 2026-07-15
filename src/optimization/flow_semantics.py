from __future__ import annotations

from typing import Any


FUEL_TERMS = (
    "natural gas",
    "hard coal",
    "coal",
    "diesel",
    "fuel",
    "heat",
    "steam",
    "coke",
    "biogas",
    "biomethane",
)
TRANSPORT_SERVICE_UNITS = (
    "ton kilometer",
    "ton-kilometer",
    "ton.km",
    "tkm",
    "person kilometer",
)
INVENTORY_FUEL_UNITS = (
    "kg",
    "kilogram",
    "g",
    "gram",
    "tonne",
    "t",
    "liter",
    "litre",
    "l",
    "mj",
    "gj",
    "kwh",
    "cubic meter",
    "m3",
    "nm3",
)


def blob(*values: Any) -> str:
    return " ".join(str(v or "").lower() for v in values)


def is_electricity_text(text: str) -> bool:
    return "electricity" in text or "power" in text


def is_fuel_inventory_exchange(text: str, unit_text: str = "") -> bool:
    text = str(text or "").lower()
    unit_text = str(unit_text or "").lower().strip()
    if not any(term in text for term in FUEL_TERMS):
        return False
    if any(unit in unit_text for unit in TRANSPORT_SERVICE_UNITS):
        return False
    if any(unit_text == unit or unit in unit_text for unit in INVENTORY_FUEL_UNITS):
        return True
    return any(marker in text for marker in ["market for diesel", "market for hard coal", "market for natural gas"])


def is_transport_service_exchange(text: str, unit_text: str = "") -> bool:
    text = str(text or "").lower()
    unit_text = str(unit_text or "").lower().strip()
    if any(unit in unit_text for unit in TRANSPORT_SERVICE_UNITS):
        return True
    return (
        any(term in text for term in ["transport, freight", "freight transport", "lorry", "rail transport", "ship transport"])
        or ("transport" in text and not is_fuel_inventory_exchange(text, unit_text))
    )


def record_text(record: dict[str, Any]) -> str:
    return blob(
        record.get("flow_name"),
        record.get("raw_flow_name"),
        record.get("canonical_flow_name"),
        record.get("flow_class"),
        record.get("provider_name"),
        record.get("reference_product"),
        record.get("provider_reference_product"),
        record.get("unit"),
        record.get("provider_unit"),
    )


def record_unit(record: dict[str, Any]) -> str:
    return str(record.get("unit") or record.get("units") or record.get("provider_unit") or "").lower()

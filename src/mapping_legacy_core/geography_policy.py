from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import re


DEFAULT_FALLBACK_LOCATIONS = ["RoW", "GLO"]


def normalize_location(location: str | None) -> str:
    """Normalize common Brightway/ecoinvent geography labels for comparison only."""
    text = str(location or "").strip()
    if not text:
        return ""
    compact = re.sub(r"\s+", " ", text).strip()
    upper = compact.upper()
    aliases = {
        "GLOBAL": "GLO",
        "REST OF WORLD": "ROW",
        "REST-OF-WORLD": "ROW",
        "REST OF-WORLD": "ROW",
        "REST-OF WORLD": "ROW",
        "ROW": "ROW",
        "GLO": "GLO",
        "RER": "RER",
        "EUROPE": "RER",
        "CN": "CN",
        "CHINA": "CN",
        "US": "US",
        "USA": "US",
        "UNITED STATES": "US",
        "JP": "JP",
        "JAPAN": "JP",
    }
    return aliases.get(upper, upper)


def display_location(location: str | None) -> str:
    norm = normalize_location(location)
    if norm == "ROW":
        return "RoW"
    return norm or ""


def location_matches_region(location_key: str, region_key: str) -> bool:
    """Return True when an ecoinvent sublocation belongs to the requested region."""
    loc = normalize_location(location_key)
    region = normalize_location(region_key)
    if not loc or not region:
        return False
    return loc == region or loc.startswith(region + "-")


def parse_location_list(value: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        raw_items = [str(x) for x in value]
    else:
        raw_items = re.split(r"[,;]", str(value))
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        loc = display_location(item)
        key = normalize_location(loc)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(loc)
    return out


@dataclass
class GeographyPolicy:
    """
    Explicit geography policy for mapping candidate ranking.

    Behavior:
    - If target_location is provided, rank exact target candidates highest.
    - If target is unavailable, use fallback locations in order, default RoW -> GLO.
    - If target_location is omitted, prefer RoW then GLO by default.
    - Never hide all other locations; they remain available but receive lower/no bonus.
      This avoids false no-candidate failures when a flow only exists in a country-specific dataset.
    """

    target_location: str | None = None
    fallback_locations: list[str] = field(default_factory=lambda: list(DEFAULT_FALLBACK_LOCATIONS))

    @classmethod
    def from_values(
        cls,
        *,
        target_location: str | None = None,
        fallback_locations: str | list[str] | tuple[str, ...] | None = None,
    ) -> "GeographyPolicy":
        parsed_fallback = parse_location_list(fallback_locations) or list(DEFAULT_FALLBACK_LOCATIONS)
        target = display_location(target_location) or None
        # Ensure target is not duplicated in fallback order.
        target_key = normalize_location(target)
        cleaned_fallback = [x for x in parsed_fallback if normalize_location(x) != target_key]
        if not cleaned_fallback:
            cleaned_fallback = list(DEFAULT_FALLBACK_LOCATIONS)
        return cls(target_location=target, fallback_locations=cleaned_fallback)

    @property
    def requested_location(self) -> str | None:
        return self.target_location

    @property
    def effective_location_order(self) -> list[str]:
        order: list[str] = []
        if self.target_location:
            order.append(display_location(self.target_location))
        order.extend(self.fallback_locations or [])
        out: list[str] = []
        seen: set[str] = set()
        for loc in order:
            d = display_location(loc)
            k = normalize_location(d)
            if not k or k in seen:
                continue
            seen.add(k)
            out.append(d)
        return out

    def score_location(self, location: str | None) -> tuple[float, list[str], dict[str, Any]]:
        """Return ranking bonus, reason strings, and audit fragment for a candidate location."""
        loc_display = display_location(location)
        loc_key = normalize_location(loc_display)
        target_key = normalize_location(self.target_location)
        fallback_order = self.fallback_locations or list(DEFAULT_FALLBACK_LOCATIONS)
        fallback_keys = [normalize_location(x) for x in fallback_order]

        reasons: list[str] = []
        bonus = 0.0
        match_type = "other_location"
        resolution = "other_location_available"

        if target_key:
            if loc_key == target_key:
                bonus = 500.0
                match_type = "target_exact"
                resolution = "target_location_match"
                reasons.append(f"geography:target_exact:{loc_display}")
            elif location_matches_region(loc_key, target_key):
                bonus = 430.0
                match_type = "target_region"
                resolution = "target_region_sublocation_match"
                reasons.append(f"geography:target_region:{loc_display}")
            elif loc_key in fallback_keys:
                idx = fallback_keys.index(loc_key)
                bonus = max(140.0 - idx * 20.0, 60.0)
                match_type = "fallback"
                resolution = f"fallback_to_{loc_display}"
                reasons.append(f"geography:fallback:{loc_display}")
            elif any(location_matches_region(loc_key, fallback_key) for fallback_key in fallback_keys):
                idx = next(i for i, fallback_key in enumerate(fallback_keys) if location_matches_region(loc_key, fallback_key))
                bonus = max(130.0 - idx * 15.0, 50.0)
                match_type = "fallback_region"
                resolution = f"fallback_region_to_{loc_display}"
                reasons.append(f"geography:fallback_region:{loc_display}")
            else:
                # Keep possible specialized datasets, but do not reward them when target/fallback is available.
                bonus = 0.0
                match_type = "non_preferred_location"
                resolution = "non_preferred_location"
                reasons.append(f"geography:non_preferred:{loc_display or 'missing'}")
        else:
            if loc_key in fallback_keys:
                idx = fallback_keys.index(loc_key)
                bonus = max(160.0 - idx * 20.0, 80.0)
                match_type = "default_preferred"
                resolution = f"default_{loc_display}"
                reasons.append(f"geography:default_preferred:{loc_display}")
            elif any(location_matches_region(loc_key, fallback_key) for fallback_key in fallback_keys):
                idx = next(i for i, fallback_key in enumerate(fallback_keys) if location_matches_region(loc_key, fallback_key))
                bonus = max(130.0 - idx * 15.0, 70.0)
                match_type = "default_region"
                resolution = f"default_region_{loc_display}"
                reasons.append(f"geography:default_region:{loc_display}")
            else:
                bonus = 0.0
                match_type = "non_default_location"
                resolution = "non_default_location"
                reasons.append(f"geography:non_default:{loc_display or 'missing'}")

        return bonus, reasons, {
            "requested_location": self.target_location,
            "selected_candidate_location": loc_display or None,
            "location_match_type": match_type,
            "geography_resolution": resolution,
            "location_fallback_order": list(fallback_order),
            "effective_location_order": self.effective_location_order,
        }

    def summarize_selected(
        self,
        *,
        selected_location: str | None,
        candidate_locations_seen: list[str],
    ) -> dict[str, Any]:
        loc_display = display_location(selected_location)
        loc_key = normalize_location(loc_display)
        target_key = normalize_location(self.target_location)
        fallback_order = self.fallback_locations or list(DEFAULT_FALLBACK_LOCATIONS)
        fallback_keys = [normalize_location(x) for x in fallback_order]

        if target_key:
            if loc_key == target_key:
                match_type = "target_exact"
                resolution = "target_location_match"
                warning = None
            elif location_matches_region(loc_key, target_key):
                match_type = "target_region"
                resolution = "target_region_sublocation_match"
                warning = None
            elif loc_key in fallback_keys:
                match_type = "fallback"
                resolution = f"fallback_to_{loc_display}"
                warning = f"requested_location_{self.target_location}_not_selected_using_{loc_display}"
            elif any(location_matches_region(loc_key, fallback_key) for fallback_key in fallback_keys):
                match_type = "fallback_region"
                resolution = f"fallback_region_to_{loc_display}"
                warning = f"requested_location_{self.target_location}_not_selected_using_{loc_display}"
            else:
                match_type = "non_preferred_location"
                resolution = "non_preferred_location"
                warning = f"requested_location_{self.target_location}_not_selected"
        else:
            if loc_key in fallback_keys:
                match_type = "default_preferred"
                resolution = f"default_{loc_display}"
                warning = None
            elif any(location_matches_region(loc_key, fallback_key) for fallback_key in fallback_keys):
                match_type = "default_region"
                resolution = f"default_region_{loc_display}"
                warning = None
            else:
                match_type = "non_default_location"
                resolution = "non_default_location"
                warning = "selected_location_not_in_default_RoW_GLO_order"

        seen: list[str] = []
        seen_keys: set[str] = set()
        for item in candidate_locations_seen:
            d = display_location(item)
            k = normalize_location(d)
            if not k or k in seen_keys:
                continue
            seen_keys.add(k)
            seen.append(d)

        return {
            "requested_location": self.target_location,
            "selected_location": loc_display or None,
            "location_match_type": match_type,
            "geography_resolution": resolution,
            "location_fallback_order": list(fallback_order),
            "effective_location_order": self.effective_location_order,
            "candidate_locations_seen": seen,
            "geography_warning": warning,
        }

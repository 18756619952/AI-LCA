from __future__ import annotations

"""Category-level retrieval profiles for semantic-contract consumption.

This module converts semantic contracts into retrieval behavior. It is not a
row-specific patch layer.
"""

from dataclasses import dataclass, asdict
from typing import Any
import re


@dataclass(frozen=True)
class CategoryRetrievalProfile:
    semantic_family: str
    detected_subtype: str | None
    primary_queries: tuple[str, ...]
    auxiliary_queries: tuple[str, ...]
    preferred_candidate_patterns: tuple[str, ...]
    required_identity_terms: tuple[str, ...]
    forbidden_identity_terms: tuple[str, ...]
    allowed_provider_dimensions: tuple[str, ...]
    audit: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def norm(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x or "").strip().lower())


def dedupe(items: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = str(item or "").strip()
        k = norm(s)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(s)
    return tuple(out)


TRANSPORT_MODE_ALIASES: dict[str, tuple[str, ...]] = {
    "rail": ("rail", "railway", "train", "freight train"),
    "barge": ("barge", "inland waterway", "inland waterways", "waterway", "waterways"),
    "lorry": ("lorry", "truck", "road"),
    "ship": ("ship", "sea", "ocean", "marine", "container ship"),
    "pipeline": ("pipeline", "pipe line"),
    "air": ("air", "aircraft", "air freight"),
}


def detect_freight_transport_mode(*texts: Any) -> str | None:
    joined = norm(" ".join(str(x or "") for x in texts))
    for mode, aliases in TRANSPORT_MODE_ALIASES.items():
        if any(a in joined for a in aliases):
            return mode
    return None


def transport_mode_terms(mode: str | None) -> tuple[str, ...]:
    if not mode:
        return ()
    return TRANSPORT_MODE_ALIASES.get(mode, (mode,))


def candidate_covers_transport_mode(required_mode: str | None, candidate_text: Any) -> bool:
    if not required_mode:
        return True
    text = norm(candidate_text)
    return any(norm(alias) in text for alias in transport_mode_terms(required_mode))


def equivalent_required_identity_terms(
    *,
    semantic_family: str | None,
    required_terms: list[str] | tuple[str, ...],
    candidate_text: Any,
) -> tuple[set[str], list[str]]:
    covered: set[str] = set()
    reasons: list[str] = []
    family = norm(semantic_family)
    text = norm(candidate_text)

    if family == "freight_transport_service":
        for term in required_terms:
            t = norm(term)
            if not t:
                continue

            if t in {"rail", "railway"} and candidate_covers_transport_mode("rail", text):
                covered.add(t)
                reasons.append("category_identity_equivalence:freight_transport:rail_to_train_or_railway")

            if t == "train" and candidate_covers_transport_mode("rail", text):
                covered.add(t)
                reasons.append("category_identity_equivalence:freight_transport:train_to_rail_family")

            if t in {"barge", "waterway", "waterways", "inland waterway", "inland waterways"} and candidate_covers_transport_mode("barge", text):
                covered.add(t)
                reasons.append("category_identity_equivalence:freight_transport:barge_to_inland_waterway_family")

            if t in {"lorry", "truck", "road"} and candidate_covers_transport_mode("lorry", text):
                covered.add(t)
                reasons.append("category_identity_equivalence:freight_transport:lorry_truck_road_family")

            if t in {"ship", "sea", "ocean", "marine"} and candidate_covers_transport_mode("ship", text):
                covered.add(t)
                reasons.append("category_identity_equivalence:freight_transport:ship_sea_family")

            if t in {"pipeline", "pipe line"} and candidate_covers_transport_mode("pipeline", text):
                covered.add(t)
                reasons.append("category_identity_equivalence:freight_transport:pipeline_family")

            if t == "freight" and candidate_covers_transport_mode("pipeline", text) and "transport" in text:
                covered.add(t)
                reasons.append("category_identity_equivalence:freight_transport:pipeline_transport_service")

    return covered, reasons


def transport_profile(
    *,
    raw_flow_name: Any = "",
    canonical_flow_name: Any = "",
    unit: Any = "",
    hints: dict[str, Any] | None = None,
) -> CategoryRetrievalProfile:
    hints = hints or {}
    identity_sources = [
        raw_flow_name,
        canonical_flow_name,
        unit,
        " ".join(str(x) for x in hints.get("required_identity_terms") or []),
    ]
    query_sources = [
        " ".join(str(x) for x in hints.get("search_queries") or []),
        " ".join(str(x) for x in hints.get("fallback_queries") or []),
        " ".join(str(x) for x in hints.get("preferred_candidate_patterns") or []),
    ]
    mode = detect_freight_transport_mode(*identity_sources) or detect_freight_transport_mode(*query_sources)

    primary: list[str] = []
    aux: list[str] = [
        "market group for transport, freight",
        "market for transport, freight",
        "transport, freight",
        "freight transport service",
    ]
    preferred: list[str] = []
    required = ["transport", "freight"]
    forbidden = ["refrigerated", "cold chain", "reefer", "cooling", "freezing", "refrigeration machine"]

    if mode == "rail":
        primary.extend([
            "market for transport, freight train",
            "market group for transport, freight train",
            "transport, freight train",
            "freight train transport",
            "railway transport freight",
        ])
        aux.extend(["train freight transport", "rail freight transport", "transport freight train"])
        preferred.extend(["market for transport, freight train", "transport, freight train"])
        required.append("rail")

    elif mode == "barge":
        primary.extend([
            "market for transport, freight, inland waterways, barge",
            "market group for transport, freight, inland waterways, barge",
            "transport, freight, inland waterways, barge",
            "transport, freight, barge",
            "barge freight transport",
        ])
        aux.extend(["inland waterway freight transport", "inland waterways transport freight", "market for transport, freight, barge"])
        preferred.extend(["transport, freight, inland waterways, barge", "transport, freight, barge"])
        required.append("barge")

    elif mode == "lorry":
        primary.extend([
            "market group for transport, freight, lorry, unspecified",
            "market for transport, freight, lorry",
            "transport, freight, lorry",
            "lorry freight transport",
            "truck freight transport",
        ])
        aux.extend(["road freight transport", "transport freight lorry", "transport freight truck"])
        preferred.extend(["market group for transport, freight, lorry, unspecified", "market for transport, freight, lorry", "transport, freight, lorry"])
        required.append("lorry")

    elif mode == "ship":
        primary.extend(["market for transport, freight, sea", "transport, freight, sea", "ship freight transport", "transport, freight, ocean"])
        aux.extend(["marine freight transport", "sea freight transport"])
        preferred.extend(["transport, freight, sea", "ship freight transport"])
        required.append("ship")

    elif mode == "pipeline":
        primary.extend([
            "market for transport, pipeline",
            "market group for transport, pipeline",
            "transport, pipeline",
            "market for transport, freight, pipeline",
            "transport, freight, pipeline",
        ])
        aux.extend(["pipeline transport", "transport by pipeline"])
        preferred.extend(["market for transport, pipeline", "transport, pipeline", "transport, freight, pipeline"])
        required.append("pipeline")

    elif mode == "air":
        primary.extend(["market for transport, freight, aircraft", "transport, freight, aircraft", "air freight transport"])
        aux.extend(["transport, freight, air", "aircraft freight transport"])
        preferred.extend(["transport, freight, aircraft", "air freight transport"])
        required.append("air")

    else:
        primary.extend(["market for transport, freight", "market group for transport, freight", "transport, freight"])
        preferred.extend(["market for transport, freight", "transport, freight"])

    return CategoryRetrievalProfile(
        semantic_family="freight_transport_service",
        detected_subtype=mode,
        primary_queries=dedupe(primary),
        auxiliary_queries=dedupe(aux),
        preferred_candidate_patterns=dedupe(preferred),
        required_identity_terms=dedupe(required),
        forbidden_identity_terms=dedupe(forbidden),
        allowed_provider_dimensions=("transport_service",),
        audit={
            "profile_source": "src.core.category_retrieval_profiles.transport_profile",
            "mode_detection_inputs": [str(x) for x in identity_sources + query_sources if str(x or "").strip()],
            "detected_mode": mode,
        },
    )


def build_category_retrieval_profile(
    *,
    semantic_family: str | None,
    raw_flow_name: Any = "",
    canonical_flow_name: Any = "",
    unit: Any = "",
    hints: dict[str, Any] | None = None,
) -> CategoryRetrievalProfile | None:
    family = norm(semantic_family)
    if family == "freight_transport_service":
        return transport_profile(
            raw_flow_name=raw_flow_name,
            canonical_flow_name=canonical_flow_name,
            unit=unit,
            hints=hints or {},
        )
    return None

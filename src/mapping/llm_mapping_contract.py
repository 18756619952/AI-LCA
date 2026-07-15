from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any


GENERIC_STOPWORDS = {
    "market", "for", "production", "of", "the", "a", "an", "and", "or",
    "supply", "from", "to", "at", "in", "by", "with", "without",
    "state", "solution", "process", "processing", "product", "reference",
    "ecoinvent", "brightway", "dataset", "activity", "group",
    "generic", "unspecified", "input", "output",
}

DOMAIN_KEYWORDS = {
    "transport_service": {
        "transport", "freight", "lorry", "truck", "rail", "ship", "aircraft",
        "ton kilometer", "ton-kilometer", "tkm",
    },
    "energy_carrier": {
        "electricity", "heat", "steam", "natural gas", "diesel", "gasoline",
        "hydrogen", "fuel", "energy", "combustion",
    },
    "waste_treatment": {
        "treatment", "waste", "landfill", "incineration", "disposal",
        "recycling", "sludge",
    },
    "equipment_or_infrastructure": {
        "machine", "equipment", "infrastructure", "plant", "building",
        "construction", "road", "factory",
    },
    "specialty_material_domain": {
        "battery", "cathode", "anode", "electrode", "lithium-ion", "li-ion",
        "cell, battery", "semiconductor", "pharmaceutical", "laboratory grade",
    },
    "biological_process_input": {
        "enzyme", "biocatalyst", "microbial", "culture", "inoculum",
        "fermentation aid", "biomass culture",
    },
    "material_supply": {
        "market for", "production of", "chemical", "material", "mineral",
        "fertiliser", "fertilizer", "salt", "acid", "base", "oxide",
        "hydroxide", "carbonate",
    },
    "direct_emission": {
        "emission", "air", "water", "soil", "biosphere",
    },
}


@dataclass
class MappingContract:
    record_id: str | None
    flow_name: str
    flow_category: str | None
    functional_role: str | None
    likely_state: str | None
    target_reference_product: str | None
    required_identity_features: list[str]
    preferred_candidate_patterns: list[str]
    forbidden_candidate_patterns: list[str]
    required_dataset_type: str | None
    proxy_allowed: bool
    proxy_equivalence_basis: str | None
    target_domain: str | None
    estimate_required_if_no_candidate: bool
    estimate_query_hints: list[str]
    source: str


def norm_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").lower()).strip()


def tokens(value: Any) -> list[str]:
    text = norm_text(value)
    raw = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)?", text)
    out: list[str] = []
    for t in raw:
        if t in GENERIC_STOPWORDS:
            continue
        if len(t) <= 1 and not any(ch.isdigit() for ch in t):
            continue
        out.append(t)
    return out


def unique(seq: list[str]) -> list[str]:
    seen = set()
    out = []
    for x in seq:
        x = norm_text(x)
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def infer_domain_from_text(*parts: Any) -> str | None:
    text = " || ".join(norm_text(p) for p in parts if p is not None)
    best_domain = None
    best_hits = 0
    for domain, kws in DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in text)
        if hits > best_hits:
            best_domain = domain
            best_hits = hits
    return best_domain


def infer_required_dataset_type(require_market: Any, target_reference_product: Any, preferred: list[str]) -> str | None:
    if require_market is True:
        return "market"
    combined = " || ".join([norm_text(target_reference_product)] + [norm_text(x) for x in preferred])
    if "market for" in combined or "market group for" in combined:
        return "market"
    if "production" in combined or "production of" in combined:
        return "production"
    return None


def build_mapping_contract(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    semantic_profile = record.get("semantic_profile") or metadata.get("semantic_profile") or {}
    strategy_hints = record.get("strategy_hints") or metadata.get("strategy_hints") or {}

    llm_frontend = strategy_hints.get("llm_frontend_result") or {}
    if not isinstance(llm_frontend, dict):
        llm_frontend = {}

    flow_name = (
        record.get("raw_flow_name")
        or record.get("canonical_flow_name")
        or record.get("flow_name")
        or semantic_profile.get("canonical_flow_name")
        or ""
    )

    flow_category = (
        semantic_profile.get("semantic_class")
        or record.get("object_type")
        or record.get("flow_type")
    )

    functional_role = (
        llm_frontend.get("functional_role")
        or strategy_hints.get("functional_role")
        or strategy_hints.get("llm_functional_role")
    )

    likely_state = (
        llm_frontend.get("likely_state")
        or strategy_hints.get("likely_state")
        or strategy_hints.get("llm_likely_state")
    )

    target_reference_product = (
        llm_frontend.get("target_reference_product")
        or strategy_hints.get("target_reference_product")
    )

    preferred = unique(
        list(strategy_hints.get("preferred_candidate_patterns") or [])
        + list(llm_frontend.get("preferred_candidate_patterns") or [])
    )
    forbidden = unique(
        list(strategy_hints.get("forbidden_candidate_patterns") or [])
        + list(llm_frontend.get("forbidden_candidate_patterns") or [])
    )

    raw_identity_terms = (
        list(strategy_hints.get("required_identity_terms") or [])
        + list(llm_frontend.get("required_identity_terms") or [])
    )

    derived_identity = []
    if target_reference_product:
        derived_identity.extend(tokens(target_reference_product))
    for pat in preferred[:3]:
        derived_identity.extend(tokens(pat))
    if not derived_identity:
        derived_identity.extend(tokens(flow_name))

    required_identity_features = unique([*raw_identity_terms, *derived_identity])

    require_market = strategy_hints.get("require_market_dataset")
    if require_market is None:
        require_market = llm_frontend.get("require_market_dataset")

    required_dataset_type = infer_required_dataset_type(
        require_market,
        target_reference_product,
        preferred,
    )

    proxy_allowed = strategy_hints.get("proxy_allowed")
    if proxy_allowed is None:
        proxy_allowed = llm_frontend.get("proxy_allowed")
    if proxy_allowed is None:
        proxy_allowed = False

    target_domain = infer_domain_from_text(
        flow_category,
        functional_role,
        flow_name,
        target_reference_product,
        " ".join(preferred),
    )

    estimate_hints = unique([
        f"{flow_name} life cycle inventory emission factor",
        f"{flow_name} production carbon footprint",
        f"{flow_name} LCA kg CO2e per unit",
    ])

    contract = MappingContract(
        record_id=record.get("record_id"),
        flow_name=str(flow_name),
        flow_category=str(flow_category) if flow_category is not None else None,
        functional_role=str(functional_role) if functional_role is not None else None,
        likely_state=str(likely_state) if likely_state is not None else None,
        target_reference_product=str(target_reference_product) if target_reference_product is not None else None,
        required_identity_features=required_identity_features,
        preferred_candidate_patterns=preferred,
        forbidden_candidate_patterns=forbidden,
        required_dataset_type=required_dataset_type,
        proxy_allowed=bool(proxy_allowed),
        proxy_equivalence_basis=str(strategy_hints.get("proxy_equivalence_basis") or llm_frontend.get("proxy_equivalence_basis") or "") or None,
        target_domain=target_domain,
        estimate_required_if_no_candidate=True,
        estimate_query_hints=estimate_hints,
        source="llm_frontend_and_semantic_strategy_contract_v1",
    )
    return asdict(contract)

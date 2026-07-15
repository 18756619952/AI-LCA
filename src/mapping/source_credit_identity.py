from __future__ import annotations

"""Identity rules for generated source-alignment avoided-product credits.

Source-alignment credit exchanges are negative technosphere inputs generated
from a literature/YAML system-expansion rule. Their row labels often contain
audit words such as "avoided", "credit", or "co-product", so candidate
selection must be anchored to the configured avoided-product queries instead of
the generated exchange label.
"""

import re
from typing import Any

from src.core.unit_registry import unit_dimension


def norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def tokens(value: Any) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", norm(value)) if t]


def token_sequence_present(needle: Any, haystack: Any) -> bool:
    nt = tokens(needle)
    ht = tokens(haystack)
    if not nt:
        return False
    if len(nt) == 1:
        return nt[0] in set(ht)
    if len(nt) > len(ht):
        return False
    for i in range(0, len(ht) - len(nt) + 1):
        if ht[i:i + len(nt)] == nt:
            return True
    return False


def dedupe(items: list[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = str(item or "").strip()
        k = norm(s)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(s)
    return out


def _values_from(obj: dict[str, Any], keys: list[str]) -> list[Any]:
    out: list[Any] = []
    for key in keys:
        value = obj.get(key)
        if isinstance(value, list):
            out.extend(value)
        elif isinstance(value, str):
            out.append(value)
    return out


def source_credit_queries_from_rule(rule: dict[str, Any] | None) -> list[str]:
    rule = rule if isinstance(rule, dict) else {}
    queries = _values_from(
        rule,
        [
            "generated_queries",
            "provider_queries",
            "avoided_product_queries",
            "search_queries",
            "query_names",
        ],
    )
    queries.extend(_values_from(rule, ["generated_flow_name", "avoided_product_name", "avoided_product_query"]))
    return dedupe(queries)


def source_credit_queries_from_hints(hints: dict[str, Any] | None) -> list[str]:
    hints = hints if isinstance(hints, dict) else {}
    queries = _values_from(
        hints,
        [
            "search_queries",
            "fallback_queries",
            "preferred_candidate_patterns",
            "preferred_query_terms",
            "query_names",
            "queries",
            "provider_queries",
            "avoided_product_queries",
        ],
    )
    rule = hints.get("credit_rule")
    if not isinstance(rule, dict):
        rule = hints.get("source_alignment_credit_rule")
    queries.extend(source_credit_queries_from_rule(rule if isinstance(rule, dict) else {}))
    target = hints.get("target_reference_product")
    if isinstance(target, str):
        queries.append(target)
    return dedupe(queries)


def source_credit_queries_from_record_policy(
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> list[str]:
    record = record if isinstance(record, dict) else {}
    policy = policy if isinstance(policy, dict) else {}
    queries: list[Any] = []
    for obj in (record, policy):
        md = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
        retrieval = md.get("source_alignment_retrieval_hints") if isinstance(md.get("source_alignment_retrieval_hints"), dict) else {}
        queries.extend(_values_from(retrieval, ["query_names", "queries", "search_queries", "provider_queries", "avoided_product_queries"]))
        rule = md.get("source_alignment_credit_rule") if isinstance(md.get("source_alignment_credit_rule"), dict) else {}
        queries.extend(source_credit_queries_from_rule(rule))
        direct_rule = obj.get("source_alignment_credit_rule") if isinstance(obj.get("source_alignment_credit_rule"), dict) else {}
        queries.extend(source_credit_queries_from_rule(direct_rule))
    return dedupe(queries)


def _strip_query_prefix(term: str) -> str:
    t = norm(term)
    for prefix in ("market group for ", "market for ", "market ", "group for ", "production of "):
        if t.startswith(prefix):
            return t[len(prefix):].strip()
    return t


def _fallback_identity_terms(text: str) -> list[str]:
    ignore = {
        "market",
        "group",
        "for",
        "production",
        "avoided",
        "credit",
        "product",
        "products",
        "source",
        "alignment",
        "generated",
        "exchange",
        "by",
        "from",
        "the",
        "and",
        "with",
        "of",
        "us",
        "row",
        "glo",
        "global",
        "regional",
    }
    return [t for t in tokens(text) if len(t) >= 3 and t not in ignore][:4]


def build_source_credit_identity_profile(
    queries: list[Any] | None = None,
    *,
    flow_name: Any = "",
    unit: Any = "",
    target_reference_product: Any = "",
    credit_rule: dict[str, Any] | None = None,
) -> dict[str, Any]:
    queries_l = dedupe([*(queries or []), *source_credit_queries_from_rule(credit_rule)])
    text = norm(" ".join([*queries_l, str(flow_name or ""), str(target_reference_product or "")]))

    profile: dict[str, Any] = {
        "schema_version": "source_credit_identity_profile_v1",
        "credit_family": "avoided_product_credit",
        "required_identity_terms": [],
        "identity_alternatives": [],
        "allowed_unit_dimensions": [],
        "source_queries": queries_l,
        "target_reference_product": str(target_reference_product or queries_l[0] if queries_l else "").strip(),
        "source_unit": str(unit or ""),
    }

    def set_profile(family: str, required: list[str], alternatives: list[list[str]], dims: list[str]) -> dict[str, Any]:
        profile["credit_family"] = family
        profile["required_identity_terms"] = dedupe(required)
        profile["identity_alternatives"] = [dedupe(group) for group in alternatives if dedupe(group)]
        profile["allowed_unit_dimensions"] = dedupe(dims)
        return profile

    if any(x in text for x in ["protein feed", "energy feed", "feed", "fodder", "soybean meal", "maize grain", "wheat grain", "ddgs", "distillers grain"]):
        return set_profile(
            "avoided_feed_product_credit",
            ["feed"],
            [["feed"], ["fodder"], ["protein feed"], ["energy feed"], ["soybean meal"], ["maize grain"], ["wheat grain"], ["distillers grain"], ["ddgs"]],
            ["mass"],
        )
    if any(x in text for x in ["electricity", "power", "grid"]):
        return set_profile(
            "avoided_electricity_credit",
            ["electricity"],
            [["electricity"]],
            ["energy"],
        )
    if "diesel" in text:
        return set_profile(
            "avoided_diesel_credit",
            ["diesel"],
            [["diesel"]],
            ["mass", "energy"],
        )
    if any(x in text for x in ["propane", "liquefied petroleum gas", "liquified petroleum gas", "lpg"]):
        return set_profile(
            "avoided_propane_or_lpg_credit",
            ["propane_or_lpg"],
            [["propane"], ["liquefied petroleum gas"], ["liquified petroleum gas"], ["lpg"]],
            ["mass", "energy"],
        )
    if any(x in text for x in ["glycerine", "glycerin", "glycerol"]):
        return set_profile(
            "avoided_glycerine_credit",
            ["glycerine_or_glycerol"],
            [["glycerine"], ["glycerin"], ["glycerol"]],
            ["mass"],
        )
    if any(x in text for x in ["potassium sulfate", "potassium sulphate", "k2o", "potassium fertiliser", "potassium fertilizer"]):
        return set_profile(
            "avoided_potassium_sulfate_credit",
            ["potassium_sulfate_or_k2o_fertilizer"],
            [["potassium sulfate"], ["potassium sulphate"], ["potassium", "sulfate"], ["potassium", "sulphate"], ["potassium fertiliser"], ["potassium fertilizer"], ["k2o"]],
            ["mass"],
        )
    if any(x in text for x in ["heat", "steam"]):
        return set_profile(
            "avoided_heat_or_steam_credit",
            ["heat_or_steam"],
            [["heat"], ["steam"]],
            ["energy"],
        )
    if any(x in text for x in ["natural gas", "biomethane", "methane"]):
        return set_profile(
            "avoided_gaseous_fuel_credit",
            ["natural_gas_or_methane"],
            [["natural gas"], ["biomethane"], ["methane"]],
            ["mass", "energy", "volume"],
        )

    stripped = [_strip_query_prefix(q) for q in queries_l if _strip_query_prefix(str(q))]
    fallback_terms = _fallback_identity_terms(" ".join(stripped[:2]))
    source_dim = unit_dimension(unit)
    dims = [] if source_dim in {"unknown", "count_or_unknown", "ratio_or_parameter"} else [source_dim]
    if fallback_terms:
        return set_profile(
            "avoided_product_credit",
            fallback_terms,
            [[term] for term in fallback_terms],
            dims,
        )
    profile["allowed_unit_dimensions"] = dims
    return profile


def source_credit_profile_from_hints(
    hints: dict[str, Any] | None,
    *,
    record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hints = hints if isinstance(hints, dict) else {}
    contract = hints.get("provider_family_contract") if isinstance(hints.get("provider_family_contract"), dict) else {}
    for obj in (hints, contract):
        profile = obj.get("source_credit_identity_profile") if isinstance(obj, dict) else None
        if isinstance(profile, dict):
            return dict(profile)
    record = record if isinstance(record, dict) else {}
    queries = source_credit_queries_from_hints(hints) or source_credit_queries_from_record_policy(record, None)
    rule = hints.get("credit_rule")
    if not isinstance(rule, dict):
        rule = hints.get("source_alignment_credit_rule")
    return build_source_credit_identity_profile(
        queries,
        flow_name=record.get("flow_name") or record.get("raw_flow_name") or record.get("canonical_flow_name"),
        unit=record.get("unit"),
        target_reference_product=hints.get("target_reference_product"),
        credit_rule=rule if isinstance(rule, dict) else None,
    )


def source_credit_profile_from_record_policy(
    record: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = record if isinstance(record, dict) else {}
    policy = policy if isinstance(policy, dict) else {}
    queries = source_credit_queries_from_record_policy(record, policy)
    rule = {}
    for obj in (record, policy):
        md = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
        if isinstance(md.get("source_alignment_credit_rule"), dict):
            rule = md["source_alignment_credit_rule"]
            break
        if isinstance(obj.get("source_alignment_credit_rule"), dict):
            rule = obj["source_alignment_credit_rule"]
            break
    return build_source_credit_identity_profile(
        queries,
        flow_name=record.get("flow_name") or record.get("raw_flow_name") or record.get("canonical_flow_name") or policy.get("flow_name"),
        unit=record.get("unit") or policy.get("unit"),
        target_reference_product=policy.get("target_reference_product"),
        credit_rule=rule,
    )


def _alternative_matches(alternative: list[str], text: str) -> bool:
    return bool(alternative) and all(token_sequence_present(term, text) for term in alternative)


def source_credit_candidate_audit(
    profile: dict[str, Any] | None,
    *,
    candidate_name: Any = "",
    reference_product: Any = "",
    unit: Any = "",
) -> dict[str, Any]:
    profile = profile if isinstance(profile, dict) else {}
    text = norm(f"{candidate_name} || {reference_product}")
    if _looks_like_treatment_service_candidate(candidate_name) and not _source_queries_explicitly_allow_candidate(profile, candidate_name):
        return {
            "ok": False,
            "status": "source_credit_treatment_service_not_explicitly_allowed",
            "credit_family": profile.get("credit_family"),
            "candidate_name": str(candidate_name or ""),
            "source_queries": profile.get("source_queries") or [],
        }
    candidate_dim = unit_dimension(unit)
    allowed_dims = [norm(x) for x in (profile.get("allowed_unit_dimensions") or []) if norm(x)]
    if allowed_dims and candidate_dim not in allowed_dims:
        return {
            "ok": False,
            "status": "source_credit_unit_dimension_mismatch",
            "credit_family": profile.get("credit_family"),
            "candidate_unit_dimension": candidate_dim,
            "allowed_unit_dimensions": allowed_dims,
        }

    alternatives = [
        [str(term).strip() for term in group if str(term).strip()]
        for group in (profile.get("identity_alternatives") or [])
        if isinstance(group, list)
    ]
    if not alternatives:
        required = [str(term).strip() for term in (profile.get("required_identity_terms") or []) if str(term).strip()]
        alternatives = [[term] for term in required]

    if alternatives:
        for alternative in alternatives:
            if _alternative_matches(alternative, text):
                return {
                    "ok": True,
                    "status": "source_credit_identity_match",
                    "credit_family": profile.get("credit_family"),
                    "matched_identity_alternative": alternative,
                    "candidate_unit_dimension": candidate_dim,
                    "allowed_unit_dimensions": allowed_dims,
                }
        return {
            "ok": False,
            "status": "source_credit_identity_mismatch",
            "credit_family": profile.get("credit_family"),
            "required_identity_terms": profile.get("required_identity_terms") or [],
            "identity_alternatives": alternatives,
            "candidate_unit_dimension": candidate_dim,
            "allowed_unit_dimensions": allowed_dims,
        }

    return {
        "ok": True,
        "status": "source_credit_no_configured_identity_terms",
        "credit_family": profile.get("credit_family"),
        "candidate_unit_dimension": candidate_dim,
        "allowed_unit_dimensions": allowed_dims,
    }


def _looks_like_treatment_service_candidate(candidate_name: Any) -> bool:
    text = norm(candidate_name)
    return any(
        term in text
        for term in (
            "treatment of ",
            "waste treatment",
            "esterification",
            "landfill",
            "incineration",
        )
    )


def _source_queries_explicitly_allow_candidate(profile: dict[str, Any], candidate_name: Any) -> bool:
    candidate = norm(candidate_name)
    if not candidate:
        return False
    for query in profile.get("source_queries") or []:
        q = norm(query)
        if not q:
            continue
        if token_sequence_present(q, candidate) or token_sequence_present(candidate, q):
            return True
    return False


def source_credit_candidate_text_matches_family(profile: dict[str, Any] | None, text: Any) -> bool:
    profile = profile if isinstance(profile, dict) else {}
    audit = source_credit_candidate_audit(
        profile,
        candidate_name=text,
        reference_product=text,
        unit="",
    )
    return bool(audit.get("ok")) and audit.get("status") != "source_credit_unit_dimension_mismatch"

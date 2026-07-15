from __future__ import annotations

"""
Database-grounded resolver for Brightway biosphere direct-emission flows.

This module resolves raw LCI emission names against the actual local Brightway
biosphere database. It is meant to replace narrow fixed-name candidate searches
for direct biosphere emissions.
"""

import inspect
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable

_TOKEN_RE = re.compile(r"[^a-z0-9<>.=+\- ]+")


def _norm_text(value: Any) -> str:
    s = "" if value is None else str(value)
    s = s.replace("μ", "u").replace("µ", "u")
    s = s.replace("–", "-").replace("—", "-")
    s = s.lower().strip()
    s = _TOKEN_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _compact(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", _norm_text(value))


def _unit_norm(value: Any) -> str:
    s = _norm_text(value)
    aliases = {
        "kg": "kilogram", "kilograms": "kilogram", "kilogram": "kilogram",
        "g": "gram", "grams": "gram", "mg": "milligram",
        "ton": "metric ton", "tons": "metric ton", "tonne": "metric ton", "tonnes": "metric ton",
    }
    return aliases.get(s, s)


_MASS_UNITS = {"kilogram", "gram", "milligram", "metric ton"}
_VOLUME_UNITS = {"cubic meter", "cubic metre", "m3", "liter", "litre", "l"}


def _preferred_database_unit_for_resolution(record_unit: Any, *, family: str | None, rule: dict[str, Any] | None) -> str | None:
    """Choose the database flow unit for resolver matching, not the raw LCI unit.

    Brightway biosphere flows are usually stored in canonical units such as
    kilogram or cubic meter. Raw LCIs often report emissions in g or mg; amount
    conversion happens after flow resolution, so matching on the raw unit would
    incorrectly hide valid database flows.
    """
    raw = _unit_norm(record_unit) if record_unit else None
    canonical = None
    if family and family in _CANONICAL_FAMILIES:
        canonical = _CANONICAL_FAMILIES[family].get("preferred_unit")
    if not canonical and rule:
        canonical = rule.get("unit")
    canonical_norm = _unit_norm(canonical) if canonical else None

    if raw in _MASS_UNITS and canonical_norm in {None, "kilogram"}:
        return "kilogram"
    if raw in _VOLUME_UNITS and canonical_norm in {None, "cubic meter", "cubic metre"}:
        return canonical_norm or "cubic meter"
    return raw or canonical_norm


def _as_tuple_categories(cats: Any) -> tuple[str, ...]:
    if cats is None:
        return tuple()
    if isinstance(cats, tuple):
        return tuple(str(x) for x in cats)
    if isinstance(cats, list):
        return tuple(str(x) for x in cats)
    if isinstance(cats, str):
        if "/" in cats:
            return tuple(x.strip() for x in cats.split("/") if x.strip())
        return (cats,)
    return tuple()


def _contains_all_tokens(text: str, query: str) -> bool:
    norm_text = _norm_text(text)
    text_tokens = {_compact(x) for x in re.split(r"\s+", norm_text) if _compact(x)}
    t = _compact(text)
    toks = [_compact(x) for x in re.split(r"\s+", _norm_text(query)) if _compact(x)]
    toks = [x for x in toks if len(x) > 1]
    if any(len(x) <= 2 for x in toks):
        return bool(toks) and all(x in text_tokens for x in toks)
    return bool(toks) and all(x in t for x in toks)


def _alias_matches_text(alias: Any, text: str) -> bool:
    compact_alias = _compact(alias)
    if not compact_alias:
        return False
    if len(compact_alias) <= 2:
        text_tokens = {_compact(x) for x in re.split(r"\s+", _norm_text(text)) if _compact(x)}
        return compact_alias in text_tokens
    return _norm_text(alias) in text


_CANONICAL_FAMILIES: dict[str, dict[str, Any]] = {
    "particulate_matter": {
        "aliases": ["particulate matter", "particulates", "particulate", "pm", "pm2.5", "pm10", "dust"],
        "contains": ["particulate matter"],
        "preferred_categories": [("air",)],
        "preferred_unit": "kilogram",
        "missing_context_policy": "prefer_pm25_conservative_fallback",
        "risk_if_fallback": "medium",
    },
    "carbon_dioxide_fossil": {
        "aliases": ["carbon dioxide, fossil", "carbon dioxide fossil", "fossil carbon dioxide", "co2 fossil", "co2, fossil"],
        "contains": ["carbon dioxide"], "preferred_categories": [("air",)], "preferred_unit": "kilogram",
        "required_name_terms": ["fossil"],
    },
    "carbon_dioxide_biogenic": {
        "aliases": ["carbon dioxide, biogenic", "carbon dioxide biogenic", "biogenic carbon dioxide", "co2 biogenic", "co2, biogenic"],
        "contains": ["carbon dioxide"], "preferred_categories": [("air",)], "preferred_unit": "kilogram",
        "required_name_terms": ["biogenic"],
    },
    "carbon_dioxide": {"aliases": ["carbon dioxide", "co2"], "contains": ["carbon dioxide"], "preferred_categories": [("air",)], "preferred_unit": "kilogram"},
    "carbon_monoxide": {"aliases": ["carbon monoxide", "co"], "contains": ["carbon monoxide"], "preferred_categories": [("air",)], "preferred_unit": "kilogram"},
    "sulfur_dioxide": {"aliases": ["sulfur dioxide", "sulphur dioxide", "so2"], "contains": ["sulfur dioxide", "sulphur dioxide"], "preferred_categories": [("air",)], "preferred_unit": "kilogram"},
    "nitrogen_oxides": {"aliases": ["nitrogen oxides", "nitrogen oxide", "nox", "no x"], "contains": ["nitrogen oxides"], "preferred_categories": [("air",)], "preferred_unit": "kilogram"},
    "nitric_oxide": {"aliases": ["nitric oxide", "nitrogen monoxide", "no"], "contains": ["nitric oxide"], "preferred_categories": [("air",)], "preferred_unit": "kilogram"},
    "nitrogen_dioxide": {"aliases": ["nitrogen dioxide", "no2"], "contains": ["nitrogen dioxide"], "preferred_categories": [("air",)], "preferred_unit": "kilogram"},
    "dinitrogen_monoxide": {"aliases": ["dinitrogen monoxide", "nitrous oxide", "n2o"], "contains": ["dinitrogen monoxide", "nitrous oxide"], "preferred_categories": [("air",)], "preferred_unit": "kilogram"},
    "tetrafluoromethane": {
        "aliases": ["tetrafluoromethane", "carbon tetrafluoride", "perfluoromethane", "methane tetrafluoro r 14", "methane, tetrafluoro-, r-14", "cf4"],
        "contains": ["tetrafluoromethane", "carbon tetrafluoride", "perfluoromethane", "methane tetrafluoro"],
        "preferred_categories": [("air",)],
        "preferred_unit": "kilogram",
        "required_name_any_terms": ["tetrafluoromethane", "carbon tetrafluoride", "perfluoromethane", "methane tetrafluoro"],
    },
    "hexafluoroethane": {
        "aliases": ["hexafluoroethane", "perfluoroethane", "ethane hexafluoro hfc 116", "ethane, hexafluoro-, hfc-116", "c2f6"],
        "contains": ["hexafluoroethane", "perfluoroethane", "ethane hexafluoro"],
        "preferred_categories": [("air",)],
        "preferred_unit": "kilogram",
        "required_name_any_terms": ["hexafluoroethane", "perfluoroethane", "ethane hexafluoro"],
    },
    "methane_fossil": {"aliases": ["methane fossil", "methane, fossil", "ch4 fossil"], "contains": ["methane"], "preferred_categories": [("air",)], "preferred_unit": "kilogram", "required_name_terms": ["fossil"]},
    "methane": {"aliases": ["methane", "ch4"], "contains": ["methane"], "preferred_categories": [("air",)], "preferred_unit": "kilogram"},
    "nmvoc": {
        "aliases": [
            "nmvoc",
            "nmhc",
            "non methane volatile organic compounds",
            "non-methane volatile organic compounds",
            "non methane hydrocarbons",
            "non-methane hydrocarbons",
            "non methane hydrocarbon",
            "non-methane hydrocarbon",
            "volatile organic compounds, non-methane",
            "voc non methane",
        ],
        "contains": ["volatile organic compounds", "non-methane hydrocarbons", "non methane hydrocarbons"],
        "preferred_categories": [("air",)],
        "preferred_unit": "kilogram",
    },
    "hydrogen_chloride": {"aliases": ["hydrogen chloride", "hcl", "hydrochloric acid"], "contains": ["hydrogen chloride"], "preferred_categories": [("air",)], "preferred_unit": "kilogram"},
    "fluoride": {"aliases": ["fluoride", "fluorides", "fluorine"], "contains": ["fluoride"], "preferred_categories": [("air",), ("water",)], "preferred_unit": "kilogram"},
    "arsenic": {"aliases": ["arsenic", "as"], "contains": ["arsenic"], "preferred_categories": [("air",), ("water",), ("soil",)], "preferred_unit": "kilogram"},
    "cadmium": {"aliases": ["cadmium", "cd"], "contains": ["cadmium"], "preferred_categories": [("air",), ("water",), ("soil",)], "preferred_unit": "kilogram"},
    "chromium": {"aliases": ["chromium", "cr"], "contains": ["chromium"], "preferred_categories": [("air",), ("water",), ("soil",)], "preferred_unit": "kilogram"},
    "mercury": {"aliases": ["mercury", "hg"], "contains": ["mercury"], "preferred_categories": [("air",), ("water",), ("soil",)], "preferred_unit": "kilogram"},
    "nickel": {"aliases": ["nickel", "ni"], "contains": ["nickel"], "preferred_categories": [("air",), ("water",), ("soil",)], "preferred_unit": "kilogram"},
    "lead": {"aliases": ["lead", "pb"], "contains": ["lead"], "preferred_categories": [("air",), ("water",), ("soil",)], "preferred_unit": "kilogram"},
    "zinc": {"aliases": ["zinc", "zn"], "contains": ["zinc"], "preferred_categories": [("air",), ("water",), ("soil",)], "preferred_unit": "kilogram"},
    "copper": {"aliases": ["copper", "cu"], "contains": ["copper"], "preferred_categories": [("air",), ("water",), ("soil",)], "preferred_unit": "kilogram"},
    "water_resource": {
        "aliases": ["water", "water input", "water consumption", "water resource"],
        "contains": ["water"],
        "preferred_categories": [("natural resource", "in water"), ("natural resource", "in ground"), ("water",)],
        "preferred_unit": "cubic meter",
    },
}


def infer_canonical_family(flow_name: str, aliases: Iterable[str] | None = None) -> str | None:
    text = _norm_text(" ".join([flow_name or "", " ".join(aliases or [])]))
    if text in {"water", "water input", "water consumption", "water resource"}:
        return "water_resource"
    if "resource water" in text or "water consumption" in text:
        return "water_resource"
    if any(x in text for x in ["pm2.5", "pm10", "particulate", "particulates", "dust"]):
        return "particulate_matter"
    if "dinitrogen monoxide" in text or "nitrous oxide" in text or re.search(r"\bn2o\b", text):
        return "dinitrogen_monoxide"
    if "tetrafluoromethane" in text or "carbon tetrafluoride" in text or "perfluoromethane" in text or re.search(r"\bcf4\b", text):
        return "tetrafluoromethane"
    if "hexafluoroethane" in text or "perfluoroethane" in text or re.search(r"\bc2f6\b", text):
        return "hexafluoroethane"
    if "nitrogen dioxide" in text or re.search(r"\bno2\b", text):
        return "nitrogen_dioxide"
    if "nitric oxide" in text or "nitrogen monoxide" in text:
        return "nitric_oxide"
    if "nitrogen oxides" in text or re.search(r"\bnox\b", text):
        return "nitrogen_oxides"
    if "sulfur dioxide" in text or "sulphur dioxide" in text or re.search(r"\bso2\b", text):
        return "sulfur_dioxide"
    if "carbon monoxide" in text:
        return "carbon_monoxide"
    if "carbon dioxide" in text or re.search(r"\bco2\b", text):
        if "biogenic" in text:
            return "carbon_dioxide_biogenic"
        return "carbon_dioxide_fossil" if "fossil" in text else "carbon_dioxide"
    if "nmvoc" in text or "non methane volatile" in text or "non-methane volatile" in text:
        return "nmvoc"
    if re.search(r"\bnmhc\b", text) or "non methane hydrocarbon" in text or "non-methane hydrocarbon" in text:
        return "nmvoc"
    if "methane" in text or re.search(r"\bch4\b", text):
        return "methane_fossil" if "fossil" in text else "methane"
    if "hydrogen chloride" in text or re.search(r"\bhcl\b", text):
        return "hydrogen_chloride"
    if "fluoride" in text or "fluorides" in text:
        return "fluoride"
    for family, spec in _CANONICAL_FAMILIES.items():
        for alias in spec.get("aliases", []):
            if _alias_matches_text(alias, text):
                return family
    return None


@dataclass
class Candidate:
    key: Any
    name: str
    categories: tuple[str, ...]
    unit: str
    score: float
    reasons: list[str]


def _iter_biosphere_flows(biosphere_db: str):
    import bw2data as bd
    db = bd.Database(biosphere_db)
    for flow in db:
        yield flow


def _get_flow_key(flow: Any) -> Any:
    try:
        return flow.key
    except Exception:
        pass
    try:
        return flow["key"]
    except Exception:
        pass
    db = getattr(flow, "database", None) or "biosphere3"
    try:
        code = flow.get("code")
    except Exception:
        code = None
    return (db, code) if code else None


def _method_has_cf(method: Any, key: Any) -> bool | None:
    if not method or not key:
        return None
    try:
        import bw2data as bd
        for k, _amount in bd.Method(method).load():
            if tuple(k) == tuple(key):
                return True
        return False
    except Exception:
        return None


def _family_search_terms(family: str | None, flow_name: str, rule: dict[str, Any] | None) -> list[str]:
    terms: list[str] = []
    if rule:
        for key in ("candidate_names", "aliases"):
            v = rule.get(key)
            if isinstance(v, list):
                terms.extend(str(x) for x in v if x)
        for key in ("canonical_substance", "common_name"):
            if rule.get(key):
                terms.append(str(rule[key]))
    if family and family in _CANONICAL_FAMILIES:
        spec = _CANONICAL_FAMILIES[family]
        terms.extend(spec.get("aliases", []))
        terms.extend(spec.get("contains", []))
    if flow_name:
        terms.append(flow_name)
    out = []
    seen = set()
    for term in terms:
        nt = _norm_text(term)
        if nt and nt not in seen:
            out.append(term)
            seen.add(nt)
    return out


def _score_flow(*, flow: Any, flow_name: str, family: str | None, search_terms: list[str], preferred_categories: list[tuple[str, ...]], preferred_unit: str | None, method: Any = None) -> Candidate | None:
    name = str(flow.get("name", ""))
    categories = _as_tuple_categories(flow.get("categories", ()))
    unit = str(flow.get("unit", ""))
    key = _get_flow_key(flow)
    nname = _norm_text(name)
    cname = _compact(name)
    score = 0.0
    reasons: list[str] = []

    if preferred_unit:
        if _unit_norm(unit) == _unit_norm(preferred_unit):
            score += 20
            reasons.append(f"unit_match:{unit}")
        else:
            return None

    if family and family in _CANONICAL_FAMILIES:
        for term in _CANONICAL_FAMILIES[family].get("required_name_terms", []):
            if _compact(term) not in cname:
                return None
        any_terms = [_compact(term) for term in _CANONICAL_FAMILIES[family].get("required_name_any_terms", []) if _compact(term)]
        if any_terms and not any(term in cname for term in any_terms):
            return None

    exact_terms = [_norm_text(t) for t in search_terms if _norm_text(t)]
    compact_terms = [_compact(t) for t in search_terms if _compact(t)]
    if nname in exact_terms:
        score += 80
        reasons.append("exact_name_or_alias_match")
    elif any(ct and ct == cname for ct in compact_terms):
        score += 75
        reasons.append("compact_exact_name_or_alias_match")
    elif any(_contains_all_tokens(name, term) for term in search_terms):
        score += 35
        reasons.append("contains_all_query_tokens")
    elif any(ct and ct in cname for ct in compact_terms if len(ct) >= 5):
        score += 20
        reasons.append("contains_alias_compact")

    if family == "particulate_matter":
        if "particulate matter" not in nname:
            return None
        raw = _norm_text(flow_name)
        pm_greater_than_10 = bool(re.search(r"(>|greater than|above)\s*10", raw) or ">10" in raw)
        if pm_greater_than_10:
            if "> 10" in nname:
                score += 90
                reasons.append("source_size_fraction_pm_gt10")
            else:
                score -= 60
        elif "2.5" in raw or "pm2" in raw:
            if "< 2.5" in nname:
                score += 70
                reasons.append("source_size_fraction_pm25")
            else:
                score -= 30
        elif "pm10" in raw or "10" in raw:
            if "> 2.5" in nname and "< 10" in nname:
                score += 65
                reasons.append("source_size_fraction_pm10")
        else:
            if "< 2.5" in nname:
                score += 60
                reasons.append("generic_pm_conservative_pm25_fallback")
            elif "> 2.5" in nname and "< 10" in nname:
                score += 30
                reasons.append("generic_pm_secondary_pm10_fraction")
            elif "> 10" in nname:
                score += 10
                reasons.append("generic_pm_coarse_fraction")

    if family == "water_resource":
        if "water" not in nname:
            return None
        if categories and categories[0] == "air":
            return None
        if categories and categories[0] == "natural resource":
            score += 80
            reasons.append("water_resource_natural_resource_category")
            if len(categories) > 1 and categories[1] in {"in water", "in ground"}:
                score += 25
                reasons.append(f"water_resource_source_compartment:{categories[1]}")
        elif categories and categories[0] == "water":
            score += 20
            reasons.append("water_resource_water_compartment_fallback")
        if "unspecified natural origin" in nname:
            score += 70
            reasons.append("water_resource_unspecified_natural_origin")

    if categories:
        for pref in preferred_categories:
            if categories == pref:
                score += 35
                reasons.append(f"category_exact:{categories}")
                break
            if len(categories) >= len(pref) and tuple(categories[:len(pref)]) == tuple(pref):
                score += 20
                reasons.append(f"category_prefix:{pref}")
                break
        if categories[0] in {"air", "water", "soil"}:
            score += 5
            reasons.append(f"environmental_category:{categories[0]}")
    if categories in {("air",), ("water",), ("soil",)}:
        score += 10
        reasons.append("base_compartment_preferred")
    elif len(categories) > 1:
        score -= 2

    has_cf = _method_has_cf(method, key)
    if has_cf is True:
        score += 5
        reasons.append("method_cf_available")
    elif has_cf is False:
        reasons.append("method_cf_not_found")

    if score <= 0:
        return None
    return Candidate(key=key, name=name, categories=categories, unit=unit, score=score, reasons=reasons)


def resolve_biosphere_flow(*, flow_name: str, record_id: str | None = None, unit: str | None = None, biosphere_db: str = "biosphere3", preferred_categories: list[Any] | None = None, canonical_family: str | None = None, aliases: list[str] | None = None, rule: dict[str, Any] | None = None, method: Any = None, allow_assumption_fallback: bool = True) -> dict[str, Any]:
    aliases = aliases or []
    rule = rule or {}
    family = canonical_family or infer_canonical_family(flow_name, aliases)
    if not family and rule:
        family = infer_canonical_family(" ".join([str(rule.get("canonical_substance", "")), str(rule.get("common_name", ""))]), rule.get("aliases") if isinstance(rule.get("aliases"), list) else [])

    pref_cats: list[tuple[str, ...]] = []
    if preferred_categories:
        pref_cats.extend(_as_tuple_categories(x) for x in preferred_categories)
    if rule.get("preferred_categories"):
        pref_cats.extend(_as_tuple_categories(x) for x in rule.get("preferred_categories", []))
    if family and family in _CANONICAL_FAMILIES:
        pref_cats.extend(_CANONICAL_FAMILIES[family].get("preferred_categories", []))
    if not pref_cats:
        pref_cats = [("air",), ("water",), ("soil",)]

    preferred_unit = _preferred_database_unit_for_resolution(unit, family=family, rule=rule)
    if family and family in _CANONICAL_FAMILIES and not preferred_unit:
        preferred_unit = _CANONICAL_FAMILIES[family].get("preferred_unit", "kilogram")
    if not preferred_unit:
        preferred_unit = "kilogram"

    search_terms = _family_search_terms(family, flow_name, rule)
    if aliases:
        search_terms.extend(aliases)

    candidates: list[Candidate] = []
    try:
        for flow in _iter_biosphere_flows(biosphere_db):
            cand = _score_flow(flow=flow, flow_name=flow_name, family=family, search_terms=search_terms, preferred_categories=pref_cats, preferred_unit=preferred_unit, method=method)
            if cand:
                candidates.append(cand)
    except Exception as exc:
        return {"status": "failed", "reason": "biosphere_database_unavailable", "record_id": record_id, "flow_name": flow_name, "biosphere_db": biosphere_db, "error": str(exc)}

    candidates.sort(key=lambda c: (-c.score, c.name, c.categories))
    top_candidates = [{"name": c.name, "categories": list(c.categories), "unit": c.unit, "key": list(c.key) if isinstance(c.key, tuple) else c.key, "score": c.score, "reasons": c.reasons} for c in candidates[:20]]

    if not candidates:
        return {"status": "failed", "reason": "biosphere_flow_not_found", "record_id": record_id, "flow_name": flow_name, "biosphere_db": biosphere_db, "canonical_family": family, "search_terms": search_terms, "preferred_categories": [list(x) for x in pref_cats], "preferred_unit": preferred_unit, "candidate_count": 0, "top_candidates": []}

    best = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None
    ambiguous = bool(second and abs(best.score - second.score) < 1e-9)
    if ambiguous:
        base = [c for c in candidates if c.categories in {("air",), ("water",), ("soil",)}]
        if base and base[0].score >= best.score:
            best = base[0]
            ambiguous = False

    assumption_required = False
    assumption_reason = None
    risk_level = "low"
    if family == "particulate_matter":
        raw = _norm_text(flow_name)
        selected_lower = _norm_text(best.name)
        if "2.5" not in raw and "pm2" not in raw and "pm10" not in raw and "< 2.5" in selected_lower:
            assumption_required = True
            assumption_reason = "generic_particulate_matter_without_size_fraction_pm25_conservative_fallback"
            risk_level = "medium"

    if ambiguous and not allow_assumption_fallback:
        return {"status": "failed", "reason": "biosphere_flow_ambiguous", "record_id": record_id, "flow_name": flow_name, "biosphere_db": biosphere_db, "canonical_family": family, "candidate_count": len(candidates), "top_candidates": top_candidates}

    selected_key = best.key
    return {
        "status": "ok",
        "resolution_status": "resolved",
        "reason": "resolved_by_database_grounded_biosphere_flow_resolver",
        "record_id": record_id,
        "flow_name": flow_name,
        "biosphere_db": biosphere_db,
        "canonical_family": family,
        "selected_name": best.name,
        "selected_categories": list(best.categories),
        "selected_unit": best.unit,
        "key": selected_key,
        "flow_key": selected_key,
        "biosphere_key": selected_key,
        "selected_flow_key": selected_key,
        "brightway_key": selected_key,
        "candidate_count": len(candidates),
        "top_candidates": top_candidates,
        "tie_breaker": best.reasons,
        "assumption_required": assumption_required,
        "assumption_reason": assumption_reason,
        "risk_level": risk_level,
        "search_terms": search_terms,
        "preferred_categories": [list(x) for x in pref_cats],
        "preferred_unit": preferred_unit,
    }


def _find_failed_biosphere_audit(obj: Any) -> dict[str, Any] | None:
    if isinstance(obj, dict):
        reason = obj.get("reason")
        status = obj.get("status")
        if reason in {"biosphere_flow_not_found_or_ambiguous", "biosphere_flow_not_found", "no_candidate_found"} or (status == "failed" and ("biosphere" in str(reason or "").lower() or obj.get("biosphere_db") or obj.get("flow_name"))):
            return obj
        for v in obj.values():
            found = _find_failed_biosphere_audit(v)
            if found:
                return found
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            found = _find_failed_biosphere_audit(v)
            if found:
                return found
    return None


def _replace_failed_audit(obj: Any, old: dict[str, Any], new: dict[str, Any]) -> Any:
    if obj is old:
        return new
    if isinstance(obj, dict):
        return {k: _replace_failed_audit(v, old, new) for k, v in obj.items()}
    if isinstance(obj, tuple):
        items = [_replace_failed_audit(v, old, new) for v in obj]
        for i, v in enumerate(items):
            if v is None and i < len(items) - 1:
                items[i] = new.get("key") or new.get("biosphere_key")
                break
        return tuple(items)
    if isinstance(obj, list):
        items = [_replace_failed_audit(v, old, new) for v in obj]
        for i, v in enumerate(items):
            if v is None and i < len(items) - 1:
                items[i] = new.get("key") or new.get("biosphere_key")
                break
        return items
    return obj


def resolve_failed_biosphere_audit(failed: dict[str, Any], *, method: Any = None) -> dict[str, Any]:
    rule = failed.get("rule") if isinstance(failed.get("rule"), dict) else {}
    aliases: list[str] = []
    if isinstance(rule.get("aliases"), list):
        aliases.extend(str(x) for x in rule["aliases"])
    if isinstance(rule.get("candidate_names"), list):
        aliases.extend(str(x) for x in rule["candidate_names"])
    search_audit = failed.get("search_audit") if isinstance(failed.get("search_audit"), dict) else {}
    if isinstance(search_audit.get("query_names"), list):
        aliases.extend(str(x) for x in search_audit["query_names"])
    return resolve_biosphere_flow(
        flow_name=str(failed.get("flow_name") or rule.get("common_name") or rule.get("canonical_substance") or ""),
        record_id=str(failed.get("record_id") or ""),
        unit=str(rule.get("unit") or failed.get("unit") or "kilogram"),
        biosphere_db=str(failed.get("biosphere_db") or "biosphere3"),
        preferred_categories=rule.get("preferred_categories") if isinstance(rule.get("preferred_categories"), list) else None,
        canonical_family=infer_canonical_family(str(failed.get("flow_name") or ""), aliases),
        aliases=aliases,
        rule=rule,
        method=method,
        allow_assumption_fallback=True,
    )


def _wrap_callable_for_biosphere_resolution(fn: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(fn, "_biosphere_resolver_wrapped", False):
        return fn
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        out = fn(*args, **kwargs)
        failed = _find_failed_biosphere_audit(out)
        if not failed:
            return out
        method = None
        if args:
            method = getattr(args[0], "method", None) or getattr(args[0], "lcia_method", None)
        resolved = resolve_failed_biosphere_audit(failed, method=method)
        if resolved.get("status") == "ok":
            resolved["wrapped_legacy_failed_audit"] = failed
            return _replace_failed_audit(out, failed, resolved)
        return out
    wrapped.__name__ = getattr(fn, "__name__", "wrapped_biosphere_resolver")
    wrapped.__doc__ = getattr(fn, "__doc__", None)
    wrapped._biosphere_resolver_wrapped = True  # type: ignore[attr-defined]
    return wrapped


def install_runtime_biosphere_resolver(namespace: dict[str, Any]) -> dict[str, Any]:
    report = {"wrapped_functions": [], "wrapped_methods": [], "errors": []}
    def should_wrap(obj: Any) -> bool:
        if not callable(obj):
            return False
        try:
            src = inspect.getsource(obj)
        except Exception:
            return False
        tokens = ["biosphere_flow_not_found_or_ambiguous", "biosphere_flow_not_found", "candidate_names", "preferred_categories"]
        return "biosphere" in src.lower() and any(t in src for t in tokens)
    for name, obj in list(namespace.items()):
        if inspect.isfunction(obj) and should_wrap(obj):
            namespace[name] = _wrap_callable_for_biosphere_resolution(obj)
            report["wrapped_functions"].append(name)
        if inspect.isclass(obj):
            for attr_name, attr in list(vars(obj).items()):
                if inspect.isfunction(attr) and should_wrap(attr):
                    try:
                        setattr(obj, attr_name, _wrap_callable_for_biosphere_resolution(attr))
                        report["wrapped_methods"].append(f"{obj.__name__}.{attr_name}")
                    except Exception as exc:
                        report["errors"].append(f"{obj.__name__}.{attr_name}: {exc}")
    namespace["_BIOSPHERE_FLOW_RESOLVER_INSTALL_REPORT"] = report
    return report


def main() -> None:
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow-name", required=True)
    ap.add_argument("--record-id", default="")
    ap.add_argument("--unit", default="kilogram")
    ap.add_argument("--biosphere-db", default="biosphere3")
    ap.add_argument("--project", default=None)
    ap.add_argument("--method", default=None)
    args = ap.parse_args()
    if args.project:
        import bw2data as bd
        bd.projects.set_current(args.project)
    result = resolve_biosphere_flow(flow_name=args.flow_name, record_id=args.record_id, unit=args.unit, biosphere_db=args.biosphere_db, method=args.method)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

try:
    import bw2data as bd
except Exception:  # pragma: no cover
    bd = None

try:
    from src.biosphere.biosphere_aliases import BIOSPHERE_ALIAS_RULES
except Exception:  # pragma: no cover
    BIOSPHERE_ALIAS_RULES = []

try:
    from src.llm.openai_compatible_client import call_openai_compatible_chat
except Exception:  # pragma: no cover
    call_openai_compatible_chat = None


@dataclass
class BiosphereMappingResult:
    ok: bool
    key: tuple[Any, ...] | None = None
    amount: float | None = None
    unit: str | None = None
    name: str | None = None
    categories: tuple[Any, ...] | None = None
    audit: dict[str, Any] | None = None
    reason: str | None = None
    selection_source: str | None = None
    confidence: str | None = None
    requires_review: bool = False


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _tokens(value: Any) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", _norm(value)) if t]


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _safe_float(value: Any) -> float | None:
    try:
        text = str(value).strip().replace(",", "")
        if not text:
            return None
        return float(text)
    except Exception:
        return None


def _get_record_value(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def _unit_alias(unit: Any) -> str:
    u = _norm(unit)
    aliases = {
        "kg": "kilogram",
        "kilogram": "kilogram",
        "kilograms": "kilogram",
        "g": "gram",
        "gram": "gram",
        "grams": "gram",
        "mg": "milligram",
        "milligram": "milligram",
        "milligrams": "milligram",
        "t": "ton",
        "ton": "ton",
        "tons": "ton",
        "tonne": "ton",
        "tonnes": "ton",
        "m3": "cubic meter",
        "m^3": "cubic meter",
        "cubic meter": "cubic meter",
        "cubic metre": "cubic meter",
        "m2": "square meter",
        "m^2": "square meter",
        "m²": "square meter",
        "square meter": "square meter",
        "square meters": "square meter",
        "square metre": "square meter",
        "square metres": "square meter",
        "ha": "hectare",
        "hectare": "hectare",
        "hectares": "hectare",
    }
    return aliases.get(u, u)



def _amount_to_target_unit(amount: float, unit: Any, target_unit: Any) -> tuple[float, str | None, str]:
    source = _unit_alias(unit)
    target = _unit_alias(target_unit)

    if not target:
        target = source

    if target == "kilogram":
        v, note = _amount_to_kg(amount, unit)
        return v, note, "kilogram"

    if target == "square meter":
        if source == "square meter":
            return amount, None, "square meter"
        if source == "hectare":
            return amount * 10000.0, f"Converted biosphere amount: {amount} ha -> {amount * 10000.0} square meter.", "square meter"
        return amount, f"No explicit biosphere area conversion applied for unit={unit!r}; amount kept as-is.", "square meter"

    if source == target:
        return amount, None, target

    return amount, f"No explicit biosphere unit conversion applied for unit={unit!r} to target_unit={target_unit!r}; amount kept as-is.", target


def _amount_to_kg(amount: float, unit: Any) -> tuple[float, str | None]:
    u = _unit_alias(unit)

    if u == "kilogram":
        return amount, None
    if u == "gram":
        return amount / 1000.0, f"Converted biosphere amount: {amount} g -> {amount / 1000.0} kg."
    if u == "milligram":
        return amount / 1_000_000.0, f"Converted biosphere amount: {amount} mg -> {amount / 1_000_000.0} kg."
    if u == "ton":
        return amount * 1000.0, f"Converted biosphere amount: {amount} ton -> {amount * 1000.0} kg."

    return amount, f"No explicit biosphere unit conversion applied for unit={unit!r}; amount kept as-is."


_BUILTIN_RULES: list[dict[str, Any]] = list(BIOSPHERE_ALIAS_RULES)

def _match_builtin_rule(flow_name: Any, unit: Any | None = None) -> dict[str, Any] | None:
    text = _norm(flow_name)
    text_tokens = set(_tokens(text))
    if text in {"water", "water input", "water consumption", "water resource"}:
        return {
            "canonical_substance": "water_resource",
            "common_name": "Water",
            "formula": None,
            "aliases": ["water"],
            "candidate_names": ["Water, unspecified natural origin", "Water"],
            "preferred_categories": ["natural resource"],
            "unit": "cubic meter",
            "confidence": "medium",
            "requires_review": True,
            "selection_source": "builtin_resource_water_rule",
        }
    if re.search(r"\b(pm|particulate(?:s)?(?: matter)?)\s*(>|greater than|above)\s*10\b", text):
        for rule in _BUILTIN_RULES:
            if _norm(rule.get("canonical_substance")) == "particulates, > 10 um":
                return dict(rule, matched_alias="pm >10")

    simplified = text
    for token in [
        "emission",
        "emissions",
        "to air",
        "air emission",
        "direct",
        "field",
        "release",
        "released",
    ]:
        simplified = simplified.replace(token, " ")
    simplified = _norm(simplified)
    simplified_tokens = set(_tokens(simplified))

    best = None
    best_score = -1

    for rule in _BUILTIN_RULES:
        aliases = [_norm(x) for x in rule.get("aliases", [])]
        score = -1
        matched_alias = None

        for alias in aliases:
            if not alias:
                continue
            alias_tokens = _tokens(alias)
            token_only = bool(rule.get("short_alias_token_match_only")) or (len(alias) <= 3 and len(alias_tokens) == 1)
            if text == alias or simplified == alias:
                score = max(score, 1000 + len(alias))
                matched_alias = alias
            elif token_only and len(alias_tokens) == 1 and (alias_tokens[0] in text_tokens or alias_tokens[0] in simplified_tokens):
                score = max(score, 650 + len(alias))
                matched_alias = alias
            elif not token_only and (alias in text or alias in simplified):
                score = max(score, 500 + len(alias))
                matched_alias = alias

        if score > best_score:
            best_score = score
            best = dict(rule, matched_alias=matched_alias)

    if best_score < 0:
        return None

    return best


def _llm_suggest_rule(record: Any) -> dict[str, Any] | None:
    if call_openai_compatible_chat is None:
        return None

    try:
        prompt = {
            "task": "Map a direct LCI emission record to likely Brightway2 biosphere elementary flow candidates.",
            "record": {
                "record_id": _get_record_value(record, "record_id"),
                "flow_name": _get_record_value(record, "flow_name"),
                "flow_type": _get_record_value(record, "flow_type"),
                "direction": _get_record_value(record, "direction"),
                "amount": _get_record_value(record, "amount"),
                "unit": _get_record_value(record, "unit"),
                "stage": _get_record_value(record, "stage"),
            },
            "instructions": [
                "Return JSON only.",
                "Do not invent Brightway2 flow keys.",
                "Return candidate_names as possible biosphere flow names.",
                "Return preferred_categories such as air, water, soil, natural resource.",
                "Use kilogram as unit if this is a mass emission.",
            ],
            "schema": {
                "canonical_substance": "string",
                "common_name": "string",
                "formula": "string or null",
                "candidate_names": ["string"],
                "preferred_categories": ["air|water|soil|natural resource"],
                "unit": "kilogram",
                "confidence": "high|medium|low",
                "requires_review": "boolean",
            },
        }

        result = call_openai_compatible_chat(
            messages=[
                {"role": "system", "content": "You are an LCA biosphere flow mapping helper. Return JSON only."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            response_format_json=True,
        )

        if not result.get("ok"):
            return None

        data = result.get("json")
        if not isinstance(data, dict):
            return None

        candidate_names = data.get("candidate_names")
        preferred_categories = data.get("preferred_categories")
        if not isinstance(candidate_names, list) or not candidate_names:
            return None

        return {
            "canonical_substance": _clean(data.get("canonical_substance")),
            "common_name": _clean(data.get("common_name")),
            "formula": _clean(data.get("formula")),
            "aliases": [],
            "candidate_names": [_clean(x) for x in candidate_names if _clean(x)],
            "preferred_categories": [_clean(x).lower() for x in preferred_categories] if isinstance(preferred_categories, list) else [],
            "unit": _clean(data.get("unit") or "kilogram"),
            "confidence": _clean(data.get("confidence") or "low").lower(),
            "requires_review": bool(data.get("requires_review", True)),
            "selection_source": "llm_suggestion",
            "llm_result": result,
        }

    except Exception:
        return None


def _candidate_view(flow: Any) -> dict[str, Any]:
    return {
        "name": str(flow.get("name") or ""),
        "categories": tuple(flow.get("categories") or ()),
        "unit": str(flow.get("unit") or ""),
        "key": tuple(flow.key),
    }


def _category_score(categories: tuple[Any, ...], preferred_categories: list[str]) -> int:
    cats = tuple(_norm(x) for x in categories)
    preferred = [_norm(x) for x in preferred_categories if _norm(x)]

    if not preferred:
        return 0

    score = 0

    for pref in preferred:
        if cats == (pref,):
            score += 1000
        elif len(cats) >= 1 and cats[0] == pref:
            score += 500
        elif pref in cats:
            score += 250

    if len(cats) == 1:
        score += 100

    score -= max(0, len(cats) - 1) * 20
    return score


def _name_score(flow_name: str, candidate_names: list[str]) -> int:
    name_l = _norm(flow_name)
    candidates = [_norm(x) for x in candidate_names if _norm(x)]

    if not candidates:
        return 0

    score = 0
    for q in candidates:
        if name_l == q:
            score = max(score, 1000)
        elif q in name_l or name_l in q:
            score = max(score, 700)
    return score


def _unit_score(flow_unit: str, target_unit: str) -> int:
    if not target_unit:
        return 0
    return 200 if _unit_alias(flow_unit) == _unit_alias(target_unit) else -200


def _rank_biosphere_candidates(
    flows: list[Any],
    *,
    candidate_names: list[str],
    preferred_categories: list[str],
    target_unit: str,
) -> list[dict[str, Any]]:
    ranked = []

    for flow in flows:
        view = _candidate_view(flow)

        score = 0
        score += _name_score(view["name"], candidate_names)
        score += _category_score(view["categories"], preferred_categories)
        score += _unit_score(view["unit"], target_unit)

        cats = tuple(_norm(x) for x in view["categories"])
        generic_category_bonus = 1 if len(cats) == 1 else 0

        ranked.append(
            {
                **view,
                "score": score,
                "generic_category_bonus": generic_category_bonus,
                "category_depth": len(cats),
            }
        )

    ranked.sort(
        key=lambda x: (
            x["score"],
            x["generic_category_bonus"],
            -x["category_depth"],
            x["name"],
            str(x["key"]),
        ),
        reverse=True,
    )

    return ranked


def _search_biosphere_flow(
    *,
    biosphere_db_name: str,
    candidate_names: list[str],
    preferred_categories: list[str],
    target_unit: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if biosphere_db_name not in bd.databases:
        return None, {
            "biosphere_db": biosphere_db_name,
            "status": "failed",
            "reason": "biosphere_database_not_found",
            "available_databases": list(bd.databases),
        }

    db = bd.Database(biosphere_db_name)

    candidate_name_l = [_norm(x) for x in candidate_names if _norm(x)]
    raw_matches = []
    pm_gt_10_requested = any(("> 10" in q or ">10" in q or "greater than 10" in q) for q in candidate_name_l)

    for flow in db:
        name_l = _norm(flow.get("name"))
        if any(name_l == q or q in name_l for q in candidate_name_l):
            raw_matches.append(flow)

    if pm_gt_10_requested and not raw_matches:
        for flow in db:
            name_l = _norm(flow.get("name"))
            if "particulate matter" in name_l and "> 10" in name_l:
                raw_matches.append(flow)

    ranked = _rank_biosphere_candidates(
        raw_matches,
        candidate_names=candidate_names,
        preferred_categories=preferred_categories,
        target_unit=target_unit,
    )

    top_candidates = [
        {
            "name": x["name"],
            "categories": x["categories"],
            "unit": x["unit"],
            "key": x["key"],
            "score": x["score"],
        }
        for x in ranked[:10]
    ]

    audit = {
        "query_names": [_norm(x) for x in candidate_names],
        "preferred_categories": preferred_categories,
        "candidate_count": len(raw_matches),
        "top_candidates": top_candidates,
    }

    if not ranked:
        audit["status"] = "failed"
        audit["reason"] = "no_candidate_found"
        return None, audit

    preferred_category_tuples = {tuple([_norm(c)]) for c in preferred_categories if _norm(c)}
    generic_preferred = []
    for x in ranked:
        cats_tuple = tuple(_norm(c) for c in x.get("categories", ()))
        if cats_tuple in preferred_category_tuples:
            generic_preferred.append(x)

    if generic_preferred:
        best = sorted(
            generic_preferred,
            key=lambda x: (-x["score"], x["category_depth"], x["name"], str(x["key"])),
        )[0]
        audit["ambiguity_resolved_by"] = "forced_generic_preferred_category"
    else:
        best = ranked[0]
        second = ranked[1] if len(ranked) > 1 else None
        if second and best["score"] == second["score"]:
            audit["ambiguity"] = "multiple_equal_best_candidates"
            audit["status"] = "failed"
            audit["reason"] = "ambiguous_best_candidate"
            return None, audit

    audit["status"] = "mapped"
    audit["selected"] = {
        "name": best["name"],
        "categories": best["categories"],
        "unit": best["unit"],
        "key": best["key"],
        "score": best["score"],
    }
    return best, audit


def map_biosphere_record(
    record: Any,
    *,
    biosphere_db_name: str = "biosphere3",
    use_llm: bool = True,
) -> dict[str, Any]:
    record_id = _get_record_value(record, "record_id")
    flow_name = _get_record_value(record, "flow_name")
    unit = _get_record_value(record, "unit")
    amount = _safe_float(_get_record_value(record, "amount"))

    if amount is None:
        return {
            "status": "failed",
            "reason": "non_numeric_emission_amount",
            "record_id": record_id,
            "flow_name": flow_name,
            "amount": _get_record_value(record, "amount"),
        }

    rule = _match_builtin_rule(flow_name, unit=unit)
    llm_result = None

    if rule is None and use_llm:
        rule = _llm_suggest_rule(record)
        if rule is not None:
            llm_result = rule.get("llm_result")

    if rule is None:
        return {
            "status": "failed",
            "reason": "no_biosphere_alias_rule_or_llm_candidate",
            "biosphere_db": biosphere_db_name,
            "record_id": record_id,
            "flow_name": flow_name,
        }

    target_unit = rule.get("unit") or "kilogram"

    resolver_result = _resolve_with_database_grounded_resolver(
        flow_name=flow_name,
        record_id=record_id,
        unit=unit,
        biosphere_db_name=biosphere_db_name,
        rule=rule,
    )
    if resolver_result.get("status") == "ok":
        converted_amount, unit_note, converted_unit = _amount_to_target_unit(
            amount,
            unit,
            resolver_result.get("selected_unit") or target_unit,
        )
        key = tuple(resolver_result.get("key") or resolver_result.get("biosphere_key") or ())
        categories = tuple(resolver_result.get("selected_categories") or ())
        return {
            "status": "mapped",
            "reason": "biosphere_flow_mapped",
            "selection_source": "database_grounded_resolver",
            "record_id": record_id,
            "flow_name": flow_name,
            "raw_amount": amount,
            "raw_unit": unit,
            "converted_amount": converted_amount,
            "amount": converted_amount,
            "unit": converted_unit,
            "target_unit": resolver_result.get("selected_unit") or target_unit,
            "unit_note": unit_note,
            "biosphere_db": biosphere_db_name,
            "biosphere_key": key,
            "flow_key": key,
            "key": key,
            "mapped_flow_name": resolver_result.get("selected_name"),
            "name": resolver_result.get("selected_name"),
            "categories": categories,
            "mapped_categories": categories,
            "mapped_unit": resolver_result.get("selected_unit"),
            "confidence": rule.get("confidence"),
            "requires_review": bool(rule.get("requires_review", False) or resolver_result.get("assumption_required")),
            "rule": {k: v for k, v in rule.items() if k != "llm_result"},
            "search_audit": resolver_result,
            "llm_result": llm_result,
        }

    selected, search_audit = _search_biosphere_flow(
        biosphere_db_name=biosphere_db_name,
        candidate_names=list(rule.get("candidate_names") or []),
        preferred_categories=list(rule.get("preferred_categories") or []),
        target_unit=target_unit,
    )

    if selected is None:
        return {
            "status": "failed",
            "reason": "biosphere_flow_not_found_or_ambiguous",
            "biosphere_db": biosphere_db_name,
            "record_id": record_id,
            "flow_name": flow_name,
            "rule": {k: v for k, v in rule.items() if k != "llm_result"},
            "search_audit": search_audit,
            "llm_result": llm_result,
        }

    converted_amount, unit_note, converted_unit = _amount_to_target_unit(amount, unit, target_unit)
    key = tuple(selected["key"])
    categories = tuple(selected.get("categories") or ())

    return {
        "status": "mapped",
        "reason": "biosphere_flow_mapped",
        "selection_source": rule.get("selection_source") or "builtin_alias_rule",
        "record_id": record_id,
        "flow_name": flow_name,
        "raw_amount": amount,
        "raw_unit": unit,
        "converted_amount": converted_amount,
        "amount": converted_amount,
        "unit": converted_unit,
        "target_unit": target_unit,
        "unit_note": unit_note,
        "biosphere_db": biosphere_db_name,
        "biosphere_key": key,
        "flow_key": key,
        "key": key,
        "mapped_flow_name": selected["name"],
        "name": selected["name"],
        "categories": categories,
        "mapped_categories": categories,
        "mapped_unit": selected["unit"],
        "confidence": rule.get("confidence"),
        "requires_review": bool(rule.get("requires_review", False)),
        "rule": {k: v for k, v in rule.items() if k != "llm_result"},
        "search_audit": search_audit,
        "llm_result": llm_result,
    }


def _resolve_with_database_grounded_resolver(
    *,
    flow_name: Any,
    record_id: Any,
    unit: Any,
    biosphere_db_name: str,
    rule: dict[str, Any],
) -> dict[str, Any]:
    try:
        from src.lca_backend.biosphere_flow_resolver import resolve_biosphere_flow
    except Exception:
        return {"status": "failed", "reason": "database_grounded_resolver_unavailable"}
    try:
        return resolve_biosphere_flow(
            flow_name=str(flow_name or ""),
            record_id=str(record_id or ""),
            unit=str(unit or ""),
            biosphere_db=biosphere_db_name,
            preferred_categories=list(rule.get("preferred_categories") or []),
            aliases=list(rule.get("aliases") or []),
            rule=rule,
        )
    except Exception as exc:
        return {"status": "failed", "reason": "database_grounded_resolver_exception", "error": str(exc)}


def map_direct_emission_record(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return map_biosphere_record(*args, **kwargs)


def map_record_to_biosphere(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return map_biosphere_record(*args, **kwargs)


class BiosphereMapper:
    def __init__(
        self,
        biosphere_db_name: str = "biosphere3",
        use_llm: bool | None = None,
        llm_assisted: bool | None = None,
        **kwargs: Any,
    ):
        self.biosphere_db_name = biosphere_db_name

        if use_llm is None and llm_assisted is None:
            self.use_llm = True
        elif use_llm is None:
            self.use_llm = bool(llm_assisted)
        else:
            self.use_llm = bool(use_llm)

    def map_record(self, record: Any) -> BiosphereMappingResult:
        result = map_biosphere_record(
            record,
            biosphere_db_name=self.biosphere_db_name,
            use_llm=self.use_llm,
        )

        if not isinstance(result, dict):
            return BiosphereMappingResult(
                ok=False,
                audit={"raw_result": result},
                reason="biosphere_mapper_returned_non_dict",
            )

        status = str(result.get("status") or "").lower()
        ok = status == "mapped"

        key = result.get("biosphere_key") or result.get("flow_key") or result.get("key")
        if key is not None:
            key = tuple(key)

        amount = result.get("converted_amount")
        if amount is None:
            amount = result.get("amount")

        try:
            amount = float(amount) if amount is not None else None
        except Exception:
            amount = None

        return BiosphereMappingResult(
            ok=ok,
            key=key,
            amount=amount,
            unit=result.get("unit") or result.get("target_unit"),
            name=result.get("mapped_flow_name") or result.get("name"),
            categories=tuple(result.get("categories") or result.get("mapped_categories") or ()),
            audit=result,
            reason=result.get("reason"),
            selection_source=result.get("selection_source"),
            confidence=result.get("confidence"),
            requires_review=bool(result.get("requires_review", False)),
        )

    def map_biosphere_record(self, record: Any) -> BiosphereMappingResult:
        return self.map_record(record)


__all__ = [
    "BiosphereMappingResult",
    "BiosphereMapper",
    "map_biosphere_record",
    "map_direct_emission_record",
    "map_record_to_biosphere",
]

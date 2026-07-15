from __future__ import annotations
# N62B_SOURCE_CREDIT_RETRIEVAL_PROFILE_V1

from typing import Any

from src.mapping_legacy_core.contracts import (
    Candidate,
    ClosureResult,
    FrontendPort,
    JudgePort,
    JudgeResult,
    MappingRecordContext,
    RetrievalPort,
    RetrievalResult,
    StrategyResult,
)
from src.mapping_legacy_core.legacy_retrieval import LegacyBehaviorRetrieval
from src.mapping_legacy_core.closure_logic import LegacyClosureLogic
from src.mapping.bw2_candidate_judge import judge_bw2_candidates
from src.mapping.bw2_llm_frontend import BW2LLMFrontend
from src.mapping.context_builder import build_process_context_pack
from src.mapping.category_policies import default_search_terms_for_object_type, infer_bio_process_role
from src.mapping.context_prior import (
    infer_contextual_query_prior,
    merge_context_prior_into_strategy_hints,
)
from src.mapping.family_policies import get_carrier_family_policy
from src.mapping.semantic_skeleton import (
    classify_object_type,
    infer_semantic_profile,
    normalize_name,
)
from src.mapping.source_credit_identity import (
    build_source_credit_identity_profile,
    source_credit_queries_from_rule,
)
from src.mapping.types import ObjectType


def _extract_active_ingredient(raw_flow_name: str) -> str | None:
    text = raw_flow_name or ""
    if "(" in text and ")" in text:
        inner = text.split("(", 1)[1].rsplit(")", 1)[0].strip()
        return inner or None
    return None


def _route_strategy(
    raw_flow_name: str,
    object_type: ObjectType,
    semantic_profile: dict[str, Any],
    context_prior: dict[str, Any] | None = None,
) -> StrategyResult:
    raw_l = (raw_flow_name or "").lower()
    canonical = str((semantic_profile or {}).get("canonical_flow_name") or raw_flow_name or "")

    hints: dict[str, Any] = {
        "preferred_candidate_patterns": [],
        "forbidden_candidate_patterns": [],
        "require_market_dataset": False,
        "target_reference_product": None,
        "required_semantic_tags": [],
        "forbidden_semantic_tags": [],
        "target_semantic_family": None,
    }

    active = _extract_active_ingredient(raw_flow_name)

    if object_type == ObjectType.FORMULATED_MATERIAL and active:
        hints["active_ingredient_anchor"] = active
        hints["preferred_candidate_patterns"] = [f"market for {active}", active]
        hints["require_market_dataset"] = True
        hints["target_reference_product"] = active
        hints["required_semantic_tags"] = ["active_ingredient_identity"]
        hints["target_semantic_family"] = "active_ingredient_market_supply"
        hints["proxy_allowed"] = True
        hints["proxy_family"] = "agrochemical_or_pesticide"
        hints["proxy_search_terms"] = [active, "herbicide", "pesticide", "agrochemical"]
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return StrategyResult("formulated_material_strategy", hints)

    if object_type == ObjectType.FORMULATED_MATERIAL:
        # Category-level handling for unspecified formulated agricultural chemicals
        # such as herbicide/pesticide/fungicide/insecticide.  This is not a
        # flow-name-specific fallback: it routes the record into a reusable
        # proxy family and leaves the final candidate choice to the generic
        # proxy-family retrieval + selector/governance stack.
        hints["require_market_dataset"] = True
        hints["proxy_allowed"] = True
        hints["proxy_family"] = "agrochemical_or_pesticide"
        hints["target_reference_product"] = canonical
        hints["preferred_candidate_patterns"] = [
            canonical,
            "herbicide",
            "pesticide",
            "agrochemical",
            "plant protection product",
        ]
        hints["proxy_search_terms"] = [
            canonical,
            "herbicide",
            "pesticide",
            "agrochemical",
            "plant protection product",
            "market for pesticide",
        ]
        hints["required_semantic_tags"] = ["agrochemical_supply", "formulated_material"]
        hints["forbidden_semantic_tags"] = [
            "waste_treatment",
            "transport_service",
            "equipment_or_infrastructure",
            "emission_flow",
        ]
        hints["target_semantic_family"] = "agrochemical_or_pesticide_supply"
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return StrategyResult("formulated_agrochemical_proxy_strategy", hints)

    if object_type == ObjectType.NUTRIENT:
        hints["require_market_dataset"] = True
        hints["required_semantic_tags"] = ["fertilizer_supply", "inorganic"]
        hints["forbidden_semantic_tags"] = [
            "organic",
            "organo_mineral",
            "manure",
            "compost",
            "waste_derived",
            "treatment_process",
            "equipment_or_infrastructure",
            "transport_service",
            "refrigerated_logistics",
        ]
        hints["target_semantic_family"] = "inorganic_fertilizer_supply"

        if "p2o5" in raw_l:
            hints["target_reference_product"] = "inorganic phosphorus fertiliser, as P2O5"
            hints["preferred_candidate_patterns"] = [
                "inorganic phosphorus fertiliser, as P2O5",
                "inorganic phosphorus fertiliser",
                "phosphorus fertiliser",
            ]
        elif "k2o" in raw_l:
            hints["target_reference_product"] = "inorganic potassium fertiliser, as K2O"
            hints["preferred_candidate_patterns"] = [
                "inorganic potassium fertiliser, as K2O",
                "inorganic potassium fertiliser",
                "potassium fertiliser",
            ]
        elif "nitrogen" in raw_l:
            hints["target_reference_product"] = "inorganic nitrogen fertiliser, as N"
            hints["preferred_candidate_patterns"] = [
                "inorganic nitrogen fertiliser, as N",
                "inorganic nitrogen fertiliser",
                "nitrogen fertiliser",
            ]

        hints["forbidden_candidate_patterns"] = [
            "organic",
            "organo-mineral",
            "manure",
            "compost",
            "waste",
            "recycled",
            "refrigerated",
            "transport",
            "vehicle",
            "equipment",
            "infrastructure",
            "treatment, sludge",
            "venting",
            "air separation",
        ]
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return StrategyResult("nutrient_strategy", hints)

    if object_type == ObjectType.TRANSPORT_SERVICE:
        hints["require_market_dataset"] = True
        hints["required_semantic_tags"] = ["transport_service", "freight"]
        hints["forbidden_semantic_tags"] = [
            "refrigerated_logistics",
            "equipment_or_infrastructure",
            "fuel_or_energy_supply",
        ]
        hints["target_semantic_family"] = "freight_transport_service"
        hints["preferred_candidate_patterns"] = [
            "market group for transport, freight, lorry, unspecified",
            "market for transport, freight, lorry",
            "transport, freight, lorry",
        ]
        hints["forbidden_candidate_patterns"] = [
            "refrigeration machine",
            "reefer",
            "freezing",
            "cooling",
            "refrigerant",
        ]
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return StrategyResult("transport_service_strategy", hints)

    if object_type in {ObjectType.UTILITY, ObjectType.ENERGY_CARRIER}:
        policy = get_carrier_family_policy(raw_flow_name, canonical)
        hints["require_market_dataset"] = bool(policy.get("require_market_dataset"))
        hints["forbidden_candidate_patterns"] = list(policy.get("hard_forbidden_patterns") or [])
        hints["preferred_candidate_patterns"] = list(policy.get("preferred_candidate_patterns") or [])
        hints["carrier_family"] = policy.get("family")
        hints["carrier_family_policy"] = dict(policy)
        hints["target_reference_product"] = canonical
        hints["required_semantic_tags"] = ["market_supply"]
        hints["forbidden_semantic_tags"] = [
            "equipment_or_infrastructure",
            "waste_treatment",
        ]
        hints["target_semantic_family"] = "market_utility_supply"
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return StrategyResult("energy_utility_strategy", hints)

    if object_type == ObjectType.BIO_INPUT:
        hints["proxy_allowed"] = True
        hints["required_semantic_tags"] = ["bio_input"]
        hints["target_semantic_family"] = "bio_input_or_proxy"
        role, preferred_terms = infer_bio_process_role(raw_flow_name)
        hints["bio_input_role"] = role
        hints["preferred_candidate_patterns"] = preferred_terms
        hints["proxy_search_terms"] = default_search_terms_for_object_type(
            object_type.value, raw_flow_name, canonical
        )
        hints = merge_context_prior_into_strategy_hints(hints, context_prior)
        return StrategyResult("bio_input_strategy", hints)

    hints["target_reference_product"] = canonical
    hints["required_semantic_tags"] = ["material_supply"]
    hints["forbidden_semantic_tags"] = [
        "transport_service",
        "refrigerated_logistics",
        "waste_treatment",
        "equipment_or_infrastructure",
    ]
    hints["target_semantic_family"] = "generic_material_supply"
    hints = merge_context_prior_into_strategy_hints(hints, context_prior)
    return StrategyResult("generic_material_strategy", hints)



# N62B_SOURCE_CREDIT_RETRIEVAL_PROFILE_V1

def _n62b_norm(value: Any) -> str:
    import re
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _n62b_dedupe(items: list[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = str(item or "").strip()
        k = _n62b_norm(s)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(s)
    return out


def _n62b_is_source_alignment_credit_metadata(md: dict[str, Any]) -> bool:
    if not isinstance(md, dict):
        return False
    if isinstance(md.get("source_alignment_credit_rule"), dict):
        return True
    rr = md.get("raw_row") if isinstance(md.get("raw_row"), dict) else {}
    return _n62b_norm(rr.get("category")) == "source_alignment_generated_credit"


def _n62b_is_source_alignment_component_metadata(md: dict[str, Any]) -> bool:
    if not isinstance(md, dict):
        return False
    if isinstance(md.get("source_alignment_component_recipe_generated"), dict):
        return True
    rr = md.get("raw_row") if isinstance(md.get("raw_row"), dict) else {}
    return _n62b_norm(rr.get("category")) == "source_alignment_component_recipe"


def _n62b_source_component_queries_from_profile(profile: dict[str, Any]) -> list[str]:
    hints = profile.get("source_alignment_retrieval_hints") if isinstance(profile.get("source_alignment_retrieval_hints"), dict) else {}
    generated = profile.get("source_alignment_component_recipe_generated") if isinstance(profile.get("source_alignment_component_recipe_generated"), dict) else {}
    semantic_contract = profile.get("semantic_contract") if isinstance(profile.get("semantic_contract"), dict) else {}

    queries: list[Any] = []
    for key in ["query_names", "queries", "search_queries", "provider_queries", "preferred_query"]:
        v = hints.get(key)
        if isinstance(v, list):
            queries.extend(v)
        elif isinstance(v, str):
            queries.append(v)
    for value in [
        hints.get("target_reference_product"),
        semantic_contract.get("target_reference_product"),
        generated.get("target_reference_product"),
    ]:
        if isinstance(value, str):
            queries.append(value)
    return _n62b_dedupe(queries)


def _n62b_source_credit_queries_from_profile(profile: dict[str, Any]) -> list[str]:
    hints = profile.get("source_alignment_retrieval_hints") if isinstance(profile.get("source_alignment_retrieval_hints"), dict) else {}
    rule = profile.get("source_alignment_credit_rule") if isinstance(profile.get("source_alignment_credit_rule"), dict) else {}

    queries: list[Any] = []
    for key in ["query_names", "queries", "search_queries", "provider_queries", "avoided_product_queries"]:
        v = hints.get(key)
        if isinstance(v, list):
            queries.extend(v)
        elif isinstance(v, str):
            queries.append(v)

    for key in ["generated_queries", "provider_queries", "avoided_product_queries", "search_queries"]:
        v = rule.get(key)
        if isinstance(v, list):
            queries.extend(v)
        elif isinstance(v, str):
            queries.append(v)

    for key in ["generated_flow_name", "avoided_product_name", "avoided_product_query"]:
        v = rule.get(key)
        if isinstance(v, str):
            queries.append(v)

    return _n62b_dedupe(queries)


def _n62b_infer_credit_family(queries: list[str], flow_name: str) -> str:
    profile = build_source_credit_identity_profile(queries, flow_name=flow_name)
    return str(profile.get("credit_family") or "avoided_product_credit")


def _n62b_credit_feed_queries(queries: list[str]) -> list[str]:
    """General feed-credit query expansion.

    Ecoinvent often does not use the phrase "animal feed"; it commonly uses
    protein feed / energy feed / crop-specific feed markets. This is category-
    level source-credit retrieval logic, not a DDGS row patch.
    """
    text = _n62b_norm(" ".join(queries))
    if not any(x in text for x in ["feed", "fodder", "soybean meal", "maize"]):
        return queries

    expanded = [
        "market for protein feed, 100% crude",
        "protein feed, 100% crude",
        "soybean meal to generic market for protein feed",
        "market for soybean meal",
        "market for maize grain, feed",
        "maize grain, feed",
        "market for wheat grain, feed",
        "wheat grain, feed",
        "market for energy feed, gross",
        "energy feed, gross",
    ]
    return _n62b_dedupe(expanded + queries)


def _n62b_source_alignment_credit_strategy(ctx: MappingRecordContext) -> StrategyResult | None:
    profile = dict(ctx.semantic_profile or {})
    if not profile.get("source_alignment_generated_credit"):
        return None

    queries = _n62b_source_credit_queries_from_profile(profile)
    queries = _n62b_credit_feed_queries(queries)
    rule = profile.get("source_alignment_credit_rule") if isinstance(profile.get("source_alignment_credit_rule"), dict) else {}
    identity_profile = build_source_credit_identity_profile(
        queries + source_credit_queries_from_rule(rule),
        flow_name=ctx.raw_flow_name or ctx.canonical_flow_name,
        unit=ctx.unit,
        credit_rule=rule,
    )
    credit_family = str(identity_profile.get("credit_family") or _n62b_infer_credit_family(queries, ctx.raw_flow_name))

    text = _n62b_norm(" ".join(queries + [ctx.raw_flow_name]))
    if credit_family == "avoided_feed_product_credit":
        required_terms = ["feed"]
        preferred = _n62b_dedupe([
            "market for protein feed, 100% crude",
            "protein feed, 100% crude",
            "soybean meal to generic market for protein feed",
            "market for maize grain, feed",
            "market for wheat grain, feed",
            "feed",
        ] + queries)
        forbidden = [
            "transport",
            "refrigerated",
            "waste treatment",
            "sewage",
            "equipment",
            "infrastructure",
            "cattle for slaughtering",
            "fish sticks",
            "ethanol production",
        ]
        target_reference_product = "protein feed, 100% crude"
    else:
        required_terms = [str(x) for x in (identity_profile.get("required_identity_terms") or []) if str(x).strip()]
        preferred = queries
        forbidden = ["transport", "waste treatment", "sewage", "equipment", "infrastructure"]
        target_reference_product = queries[0] if queries else ctx.canonical_flow_name

    hints = {
        "preferred_candidate_patterns": preferred,
        "forbidden_candidate_patterns": forbidden,
        "require_market_dataset": False,
        "target_reference_product": target_reference_product,
        "required_semantic_tags": ["source_alignment_credit_provider"],
        "forbidden_semantic_tags": ["transport_service", "waste_treatment", "equipment_or_infrastructure"],
        "target_semantic_family": "source_alignment_avoided_product_credit",
        "source_alignment_credit_family": credit_family,
        "search_queries": queries,
        "fallback_queries": queries,
        "required_identity_terms": required_terms,
        "forbidden_identity_terms": forbidden,
        "proxy_allowed": True,
        "equivalence_basis": "source_alignment_avoided_product_credit",
        "credit_rule": rule,
        "source_credit_identity_profile": identity_profile,
    }
    return StrategyResult("source_alignment_credit_strategy", hints)


def _n62b_source_alignment_component_strategy(ctx: MappingRecordContext) -> StrategyResult | None:
    profile = dict(ctx.semantic_profile or {})
    if not profile.get("source_alignment_component_recipe_generated"):
        return None

    queries = _n62b_source_component_queries_from_profile(profile)
    semantic_contract = profile.get("semantic_contract") if isinstance(profile.get("semantic_contract"), dict) else {}
    target_reference_product = (
        semantic_contract.get("target_reference_product")
        or (profile.get("source_alignment_retrieval_hints") or {}).get("target_reference_product")
        or (queries[0] if queries else ctx.canonical_flow_name)
    )
    semantic_class = str(semantic_contract.get("semantic_class") or profile.get("semantic_class") or "").strip()

    hints = {
        "preferred_candidate_patterns": queries,
        "preferred_query_terms": queries,
        "search_queries": queries,
        "fallback_queries": queries,
        "forbidden_candidate_patterns": ["transport", "waste treatment", "sewage", "equipment", "infrastructure"],
        "require_market_dataset": False,
        "target_reference_product": str(target_reference_product or "").strip() or None,
        "required_semantic_tags": ["source_alignment_component_provider"],
        "forbidden_semantic_tags": ["transport_service", "waste_treatment", "equipment_or_infrastructure"],
        "target_semantic_family": None,
        "semantic_class": semantic_class,
        "proxy_allowed": True,
        "equivalence_basis": "source_alignment_component_recipe_provider_mapping",
        "source_alignment_component_recipe_generated": dict(profile.get("source_alignment_component_recipe_generated") or {}),
        "source_alignment_retrieval_hints": dict(profile.get("source_alignment_retrieval_hints") or {}),
    }
    return StrategyResult("source_alignment_component_recipe_strategy", hints)


class LegacyCompatibleFrontend(FrontendPort):
    def __init__(self, use_llm_frontend: bool = True):
        self.llm_frontend = BW2LLMFrontend(enabled=use_llm_frontend)

    def build_context(self, record: Any, structured_lci: Any) -> MappingRecordContext:
        norm = normalize_name(record.flow_name)
        md = getattr(record, "metadata", {}) if isinstance(getattr(record, "metadata", {}), dict) else {}

        object_type = classify_object_type(
            raw_flow_name=record.flow_name,
            canonical_flow_name=norm,
            flow_type=getattr(record, "flow_type", None),
            unit=record.unit,
        )

        # N62B_SOURCE_CREDIT_RETRIEVAL_PROFILE_V1
        # Generated source-credit exchanges are technosphere provider records,
        # but their retrieval identity comes from source-alignment rules rather
        # than generic material-name matching.
        if _n62b_is_source_alignment_credit_metadata(md) or _n62b_is_source_alignment_component_metadata(md):
            object_type = ObjectType.MATERIAL

        semantic_profile = infer_semantic_profile(record, object_type, norm)

        if _n62b_is_source_alignment_credit_metadata(md):
            semantic_profile["source_alignment_generated_credit"] = True
            semantic_profile["semantic_class"] = "source_alignment_avoided_product_credit"
            if isinstance(md.get("source_alignment_credit_rule"), dict):
                semantic_profile["source_alignment_credit_rule"] = dict(md.get("source_alignment_credit_rule") or {})
            if isinstance(md.get("source_alignment_retrieval_hints"), dict):
                semantic_profile["source_alignment_retrieval_hints"] = dict(md.get("source_alignment_retrieval_hints") or {})
            if isinstance(md.get("semantic_contract"), dict):
                semantic_profile["semantic_contract"] = dict(md.get("semantic_contract") or {})

        if _n62b_is_source_alignment_component_metadata(md):
            semantic_profile["source_alignment_component_recipe_generated"] = dict(md.get("source_alignment_component_recipe_generated") or {})
            if isinstance(md.get("source_alignment_retrieval_hints"), dict):
                semantic_profile["source_alignment_retrieval_hints"] = dict(md.get("source_alignment_retrieval_hints") or {})
            if isinstance(md.get("semantic_contract"), dict):
                semantic_profile["semantic_contract"] = dict(md.get("semantic_contract") or {})
                if md["semantic_contract"].get("semantic_class"):
                    semantic_profile["semantic_class"] = md["semantic_contract"].get("semantic_class")

        context_pack = build_process_context_pack(record=record, structured_lci=structured_lci)
        context_prior = infer_contextual_query_prior(
            context_pack=dict(context_pack),
            raw_flow_name=record.flow_name,
            object_type=object_type.value,
            semantic_profile=dict(semantic_profile),
            config=None,
        )
        return MappingRecordContext(
            record_id=record.record_id,
            raw_flow_name=record.flow_name,
            canonical_flow_name=norm,
            amount=float(record.amount),
            unit=record.unit,
            flow_type=getattr(record, "flow_type", None),
            stage=record.stage,
            process_name=getattr(record, "process_name", None),
            object_type=object_type.value,
            semantic_profile=dict(semantic_profile),
            context_pack=dict(context_pack),
            context_prior=dict(context_prior),
        )

    def infer_strategy(self, ctx: MappingRecordContext) -> StrategyResult:
        # N62B_SOURCE_CREDIT_RETRIEVAL_PROFILE_V1
        # For source-credit rows, YAML/source-alignment evidence controls the
        # retrieval strategy. Do not let generic LLM frontend convert it into a
        # strict "animal + feed" material identity that filters out ecoinvent
        # protein-feed / energy-feed providers.
        source_credit_strategy = _n62b_source_alignment_credit_strategy(ctx)
        if source_credit_strategy is not None:
            return source_credit_strategy
        source_component_strategy = _n62b_source_alignment_component_strategy(ctx)
        if source_component_strategy is not None:
            return source_component_strategy

        object_type = ObjectType(ctx.object_type)
        strategy = _route_strategy(
            ctx.raw_flow_name,
            object_type,
            dict(ctx.semantic_profile),
            context_prior=dict(ctx.context_prior),
        )

        llm_result = self.llm_frontend.infer_frontend(
            record={
                "record_id": ctx.record_id,
                "raw_flow_name": ctx.raw_flow_name,
                "canonical_flow_name": ctx.canonical_flow_name,
                "amount": ctx.amount,
                "unit": ctx.unit,
                "flow_type": ctx.flow_type,
                "stage": ctx.stage,
                "object_type": ctx.object_type,
                "process_name": ctx.process_name,
            },
            context_pack=dict(ctx.context_pack),
            semantic_profile=dict(ctx.semantic_profile),
            heuristic_prior=dict(ctx.context_prior),
            strategy_name=strategy.strategy_name,
            strategy_hints=dict(strategy.strategy_hints),
        )

        merged = self.llm_frontend.apply_frontend_to_strategy_hints(
            strategy_hints=dict(strategy.strategy_hints),
            llm_frontend_result=dict(llm_result),
        )
        return StrategyResult(strategy.strategy_name, merged)


class LegacyCompatibleRetrieval(RetrievalPort):
    def __init__(
        self,
        project_name: str,
        database_name: str,
        *,
        target_location: str | None = None,
        location_fallback: str | list[str] | tuple[str, ...] | None = None,
    ):
        self.retrieval = LegacyBehaviorRetrieval(
            project_name=project_name,
            database_name=database_name,
            target_location=target_location,
            location_fallback=location_fallback,
        )

    def retrieve(self, ctx: MappingRecordContext, strategy: StrategyResult) -> RetrievalResult:
        return self.retrieval.retrieve(ctx, strategy)


class LegacyCompatibleJudge(JudgePort):
    def judge(
        self,
        ctx: MappingRecordContext,
        strategy: StrategyResult,
        retrieval: RetrievalResult,
    ) -> JudgeResult:
        raw = judge_bw2_candidates(
            raw_flow_name=ctx.raw_flow_name,
            object_type=ctx.object_type,
            strategy_name=strategy.strategy_name,
            strategy_hints=strategy.strategy_hints,
            candidates=[c.to_dict() for c in retrieval.candidates],
            record={
                "record_id": ctx.record_id,
                "raw_flow_name": ctx.raw_flow_name,
                "canonical_flow_name": ctx.canonical_flow_name,
                "amount": ctx.amount,
                "unit": ctx.unit,
                "flow_type": ctx.flow_type,
                "stage": ctx.stage,
                "object_type": ctx.object_type,
                "process_name": ctx.process_name,
            },
            context_pack=dict(ctx.context_pack),
            semantic_profile=dict(ctx.semantic_profile),
        )
        selected = raw.get("selected_candidate")
        selected_candidate = Candidate(**selected) if selected else None
        return JudgeResult(
            selected_candidate=selected_candidate,
            selected_decision=raw.get("selected_decision") or "unresolved",
            selected_score=raw.get("selected_score"),
            selected_reasons=list(raw.get("selected_reasons") or []),
            scored_candidates=list(raw.get("scored_candidates") or []),
            judge_backend=raw.get("judge_backend") or "unknown",
            selection_mode=raw.get("selection_mode") or "unknown",
            rule_decision=raw.get("rule_decision"),
            rule_score=raw.get("rule_score"),
            rule_reasons=list(raw.get("rule_reasons") or []),
            llm_reviewer_result=dict(raw.get("llm_reviewer_result") or {}),
            reviewer_final_reasons=list(raw.get("reviewer_final_reasons") or []),
        )


class LegacyCompatibleClosure:
    def __init__(self):
        self.logic = LegacyClosureLogic()

    def close(
        self,
        ctx: MappingRecordContext,
        strategy: StrategyResult,
        retrieval: RetrievalResult,
        judge: JudgeResult,
    ) -> ClosureResult:
        return self.logic.close(ctx, strategy, retrieval, judge)

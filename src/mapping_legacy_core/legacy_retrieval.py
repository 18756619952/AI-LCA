from __future__ import annotations
# N63_CONTRACT_FIRST_RETRIEVAL_SELECTOR_PROVIDER_ROOT_V1
# N62B_SOURCE_CREDIT_RETRIEVAL_PROFILE_V1

from dataclasses import dataclass
from typing import Any
import os
import re
from src.mapping.proxy_family_registry import load_proxy_family_registry
from src.mapping.category_policies import (
    identity_overlap_score,
    looks_like_bulk_mineral_or_ph_regulator,
    material_identity_gate,
)
from src.mapping.provider_family_contracts import (
    align_strategy_hints_to_provider_contract,
    check_provider_family_compatibility,
)
from src.mapping.source_credit_identity import (
    source_credit_candidate_audit,
    source_credit_profile_from_hints,
)
from src.mapping.lci_ontology_registry import (
    ROUTE_BIOSPHERE_FLOW,
    ROUTE_STRUCTURAL_OUTPUT,
    ROUTE_UNKNOWN_REVIEW,
)

import bw2data as bd

IDENTITY_TERM_EQUIVALENTS = {
    "aluminum": ("aluminium",),
    "aluminium": ("aluminum",),
    "aluminum oxide": ("aluminium oxide", "alumina"),
    "aluminium oxide": ("aluminum oxide", "alumina"),
    "alumina": ("aluminium oxide", "aluminum oxide"),
}

# N60_CONTRACT_CONSUMING_CATEGORY_RETRIEVAL_V1
from src.core.unit_registry import unit_dimension
from src.core.category_retrieval_profiles import (
    build_category_retrieval_profile,
    equivalent_required_identity_terms,
    candidate_covers_transport_mode,
)

from src.mapping_legacy_core.geography_policy import GeographyPolicy, display_location
from src.mapping_legacy_core.contracts import (
    Candidate,
    MappingRecordContext,
    RetrievalResult,
    StrategyResult,
)


@dataclass
class RetrievalContract:
    primary_queries: list[str]
    auxiliary_queries: list[str]
    target_reference_product: str | None
    target_semantic_family: str | None
    provider_family_contract: dict[str, Any]
    provider_family_hint_profile: dict[str, Any]
    primary_family: str | None
    secondary_family: str | None
    route_type: str | None
    canonical_targets: list[str]
    retrieval_queries: list[str]
    unit_dimensions: list[str]
    direct_allowed: bool
    unknown_fallback: bool
    aggregate_flow: bool
    aggregate_proxy_policy: str | None
    exact_aggregate_provider_terms: list[str]
    component_proxy_terms: list[str]
    central_proxy_strategy: str | None
    sensitivity_proxy_candidates: list[str]
    required_identity_terms: list[str]
    forbidden_identity_terms: list[str]
    proxy_allowed: bool


class LegacyBehaviorRetrieval:
    def __init__(
        self,
        project_name: str,
        database_name: str,
        *,
        target_location: str | None = None,
        location_fallback: str | list[str] | tuple[str, ...] | None = None,
    ):
        self.project_name = project_name
        self.database_name = database_name
        self.geography_policy = GeographyPolicy.from_values(
            target_location=target_location,
            fallback_locations=location_fallback,
        )

    def _db(self):
        bd.projects.set_current(self.project_name)
        if self.database_name not in bd.databases:
            raise RuntimeError(
                f"Brightway database '{self.database_name}' not found in project '{self.project_name}'. "
                f"Available: {list(bd.databases)}"
            )
        return bd.Database(self.database_name)

    @staticmethod
    def _norm(text: str | None) -> str:
        text_l = str(text or "").strip().lower()
        text_l = text_l.replace("aluminium", "aluminum")
        return re.sub(r"\s+", " ", text_l)

    @staticmethod
    def _tokenize(text: str | None) -> list[str]:
        return [t for t in re.split(r"[^a-zA-Z0-9]+", LegacyBehaviorRetrieval._norm(text)) if t]

    # N63_CONTRACT_FIRST_RETRIEVAL_SELECTOR_PROVIDER_ROOT_V1
    @staticmethod
    def _token_sequence_present(needle: str | None, haystack: str | None) -> bool:
        """Token/phrase identity match.

        This prevents false identity matches where e.g. carbonate is counted
        inside percarbonate or bicarbonate. Descriptive substring overlap can
        still help lexical ranking, but identity gates must be token-aware.
        """
        nt = LegacyBehaviorRetrieval._tokenize(needle)
        ht = LegacyBehaviorRetrieval._tokenize(haystack)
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

    def _identity_term_present(self, term: str | None, text: str | None) -> bool:
        if self._token_sequence_present(term, text):
            return True
        term_l = self._norm(term)
        return any(
            self._token_sequence_present(equivalent, text)
            for equivalent in IDENTITY_TERM_EQUIVALENTS.get(term_l, ())
        )

    def _reference_product_should_anchor_identity(self, contract: RetrievalContract) -> bool:
        profile = contract.provider_family_hint_profile or {}
        provider_contract = contract.provider_family_contract or {}
        family_text = self._norm(" ".join(str(x or "") for x in [
            contract.target_semantic_family,
            contract.primary_family,
            contract.secondary_family,
            profile.get("provider_family"),
            profile.get("primary_family"),
            profile.get("secondary_family"),
            provider_contract.get("flow_family"),
            provider_contract.get("primary_family"),
            provider_contract.get("secondary_family"),
        ]))
        if any(x in family_text for x in ["fuel", "energy", "transport", "freight", "waste"]):
            return False
        return any(x in family_text for x in ["material", "chemical", "mineral", "metal", "catalyst", "reagent"])

    def _all_identity_terms_present(self, terms: list[str] | tuple[str, ...], text: str | None) -> bool:
        cleaned = [self._norm(x) for x in terms if self._norm(x)]
        return bool(cleaned) and all(self._identity_term_present(x, text) for x in cleaned)

    def _record_view(self, ctx: MappingRecordContext) -> dict[str, Any]:
        record = {
            "record_id": ctx.record_id,
            "flow_name": ctx.raw_flow_name or ctx.canonical_flow_name,
            "raw_flow_name": ctx.raw_flow_name,
            "canonical_flow_name": ctx.canonical_flow_name,
            "amount": ctx.amount,
            "unit": ctx.unit,
            "flow_type": ctx.flow_type,
            "stage": ctx.stage,
            "process_name": ctx.process_name,
            "object_type": ctx.object_type,
            "semantic_class": (ctx.semantic_profile or {}).get("semantic_class"),
            "semantic_profile": dict(ctx.semantic_profile or {}),
            "context_pack": dict(ctx.context_pack or {}),
            "context_prior": dict(ctx.context_prior or {}),
        }
        semantic_contract = (ctx.semantic_profile or {}).get("semantic_contract")
        if isinstance(semantic_contract, dict):
            record["semantic_contract"] = dict(semantic_contract)
        metadata: dict[str, Any] = {}
        for key in [
            "source_alignment_retrieval_hints",
            "source_alignment_component_recipe_generated",
            "source_alignment_credit_rule",
        ]:
            value = (ctx.semantic_profile or {}).get(key)
            if isinstance(value, dict):
                metadata[key] = dict(value)
        if metadata:
            record["metadata"] = metadata
        return record

    @staticmethod
    def _merge_query_terms(*items: Any) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for item in items:
            values = item if isinstance(item, list) else ([] if item is None else [item])
            for value in values:
                s = str(value or "").strip()
                key = LegacyBehaviorRetrieval._norm(s)
                if not key or key in seen:
                    continue
                seen.add(key)
                out.append(s)
        return out

    @staticmethod
    def _singularize_query_token(token: str) -> str:
        token_l = LegacyBehaviorRetrieval._norm(token)
        if not token_l:
            return token_l
        invariant = {
            "gas",
            "glass",
            "process",
            "bios",
            "as",
            "ss",
            "us",
            "is",
        }
        if token_l in invariant or len(token_l) <= 3:
            return token_l
        if token_l.endswith("ies") and len(token_l) > 4:
            return token_l[:-3] + "y"
        if token_l.endswith("s") and not token_l.endswith(("ss", "us", "is")):
            return token_l[:-1]
        return token_l

    @classmethod
    def _query_variants(cls, query: str | None, *, include_market_variants: bool = False) -> list[str]:
        """Return bounded lexical variants for commodity retrieval.

        The LLM often supplies chemically correct plural phrases such as
        ``iron ore pellets`` while ecoinvent may use a singular reference
        product (``iron pellet``).  These variants improve recall without
        weakening downstream identity gates.
        """
        q = str(query or "").strip()
        q_norm = cls._norm(q)
        if not q_norm:
            return []

        variants = [q]
        tokens = cls._tokenize(q_norm)
        if tokens:
            singular_tokens = [cls._singularize_query_token(t) for t in tokens]
            singular = " ".join(singular_tokens).strip()
            if singular and singular != q_norm:
                variants.append(singular)

        generic_queries = {
            "market for material",
            "production",
            "material",
            "feedstock",
            "input",
            "market for",
            "market group for",
        }
        if include_market_variants:
            for variant in list(variants):
                v_norm = cls._norm(variant)
                if (
                    v_norm
                    and v_norm not in generic_queries
                    and not v_norm.startswith(("market for ", "market group for ", "production of ", "treatment of "))
                    and len(cls._tokenize(v_norm)) <= 6
                ):
                    variants.append(f"market for {variant}")

        return cls._merge_query_terms(variants)

    def _expand_query_terms(self, terms: list[str], *, include_market_variants: bool = False) -> list[str]:
        expanded: list[str] = []
        for term in terms:
            expanded.extend(self._query_variants(term, include_market_variants=include_market_variants))
        return self._merge_query_terms(expanded)

    def _sanitize_forbidden_identity_terms(
        self,
        forbidden_terms: list[str],
        *,
        required_terms: list[str],
        positive_terms: list[str],
    ) -> list[str]:
        """Remove LLM self-contradictions from negative identity terms.

        Broad negatives are useful for excluding wrong domains (wood/plastic
        pellets), but they must not block the very identity the strategy asks
        us to retrieve (for example forbidding ``ore`` while searching for
        ``iron ore pellet``).  Candidate-specific forbidden patterns are still
        applied later after the candidate has passed the positive identity gate.
        """
        required_norm = {self._norm(x) for x in required_terms if self._norm(x)}
        positives = [self._norm(x) for x in positive_terms if self._norm(x)]
        out: list[str] = []
        for term in forbidden_terms:
            term_norm = self._norm(term)
            if not term_norm:
                continue
            if term_norm in required_norm:
                continue
            conflicts_with_positive = False
            for positive in positives:
                if not self._token_sequence_present(term_norm, positive):
                    continue
                if required_norm and any(self._token_sequence_present(req, positive) for req in required_norm):
                    conflicts_with_positive = True
                    break
            if conflicts_with_positive:
                continue
            out.append(term)
        return self._merge_query_terms(out)

    def _build_contract(self, ctx: MappingRecordContext, strategy: StrategyResult) -> RetrievalContract:
        record_view = self._record_view(ctx)
        policy_view = {
            "flow_name": ctx.raw_flow_name or ctx.canonical_flow_name,
            "raw_flow_name": ctx.raw_flow_name,
            "canonical_flow_name": ctx.canonical_flow_name,
            "semantic_class": (ctx.semantic_profile or {}).get("semantic_class"),
            "unit": ctx.unit,
        }
        original_hints = dict(strategy.strategy_hints or {})
        if self._norm(original_hints.get("target_semantic_family")) == "source_alignment_avoided_product_credit":
            hints = original_hints
            source_credit_profile = source_credit_profile_from_hints(original_hints, record=record_view)
            source_credit_dims = [
                str(x).strip()
                for x in (source_credit_profile.get("allowed_unit_dimensions") or [])
                if str(x).strip()
            ]
            provider_contract = {
                "contract_version": "provider_family_contract_source_alignment_credit_identity_v1",
                "flow_family": "source_alignment_avoided_product_credit",
                "primary_family": "source_alignment",
                "secondary_family": "avoided_product_credit",
                "route_type": "technosphere_provider",
                "canonical_targets": [],
                "retrieval_queries": list(original_hints.get("search_queries") or []),
                "unit_dimensions": source_credit_dims or ["mass", "energy", "transport_service", "volume"],
                "direct_allowed": True,
                "proxy_policy": "source_alignment_review",
                "unknown_fallback": False,
                "aggregate_flow": False,
                "source_credit_identity_profile": source_credit_profile,
            }
            hint_profile = {"provider_family_contract": provider_contract}
        else:
            hints = align_strategy_hints_to_provider_contract(
                original_hints,
                record=record_view,
                policy=policy_view,
            )
            provider_contract = dict(hints.get("provider_family_contract") or {})
            hint_profile = dict(hints.get("provider_family_hint_profile") or {})
        target_reference_product = str(hints.get("target_reference_product") or "").strip() or None
        preferred = [str(x).strip() for x in (hints.get("preferred_candidate_patterns") or []) if str(x).strip()]
        family = str(hints.get("target_semantic_family") or "").strip() or None

        primary: list[str] = []
        aux: list[str] = []

        if target_reference_product:
            primary.append(target_reference_product)

        canonical_targets = self._merge_query_terms(provider_contract.get("canonical_targets"))
        retrieval_queries = self._merge_query_terms(provider_contract.get("retrieval_queries"))
        profile_queries = self._merge_query_terms(hint_profile.get("preferred_query_terms"), hints.get("preferred_query_terms"))
        for q in self._merge_query_terms(retrieval_queries, canonical_targets, profile_queries):
            if not target_reference_product or self._norm(q) != self._norm(target_reference_product):
                primary.append(q)

        for p in preferred:
            if not target_reference_product or self._norm(p) != self._norm(target_reference_product):
                aux.append(p)

        if ctx.canonical_flow_name and (
            not target_reference_product or self._norm(ctx.canonical_flow_name) != self._norm(target_reference_product)
        ):
            aux.append(ctx.canonical_flow_name)

        if ctx.raw_flow_name and self._norm(ctx.raw_flow_name) not in {self._norm(x) for x in primary + aux}:
            aux.append(ctx.raw_flow_name)

        if family == "inorganic_fertilizer_supply":
            aux.extend(["inorganic fertiliser", "fertiliser", "fertilizer"])
        elif family == "freight_transport_service":
            # N60_CONTRACT_CONSUMING_CATEGORY_RETRIEVAL_V1
            profile = build_category_retrieval_profile(
                semantic_family=family,
                raw_flow_name=ctx.raw_flow_name,
                canonical_flow_name=ctx.canonical_flow_name,
                unit=getattr(ctx, "unit", None),
                hints=hints,
            )
            if profile:
                primary.extend(list(profile.primary_queries))
                aux.extend(list(profile.auxiliary_queries))
                preferred.extend(list(profile.preferred_candidate_patterns))
                current_required = list(hints.get("required_identity_terms") or [])
                hints["required_identity_terms"] = list(dict.fromkeys(current_required + list(profile.required_identity_terms)))
                current_forbidden = list(hints.get("forbidden_identity_terms") or [])
                hints["forbidden_identity_terms"] = list(dict.fromkeys(current_forbidden + list(profile.forbidden_identity_terms)))
                hints["category_retrieval_profile"] = profile.to_dict()
            else:
                aux.extend(["transport, freight", "freight transport"])
        elif family == "market_utility_supply":
            aux.extend(["market for", "market group for"])

        def dedupe(items: list[str]) -> list[str]:
            out: list[str] = []
            seen = set()
            for item in items:
                k = self._norm(item)
                if not k or k in seen:
                    continue
                seen.add(k)
                out.append(item)
            return out

        # LLM mapping-contract queries are first-class retrieval signals.
        # They are stricter than category-level proxy-family terms and must
        # survive into retrieval metadata and identity gates.
        for q in list(hints.get("search_queries") or []):
            q = str(q).strip()
            if q:
                primary.append(q)
        for q in list(hints.get("fallback_queries") or []):
            q = str(q).strip()
            if q:
                aux.append(q)

        include_market_query_variants = bool(hints.get("require_market_dataset")) or family in {
            "generic_material_supply",
            "commodity_chemical_supply",
            "metal_or_metal_catalyst_supply",
            "catalyst_or_process_reagent_supply",
            "fuel_or_energy_carrier_supply",
            "industrial_gas_supply",
            "water_supply",
        }
        primary = self._expand_query_terms(primary, include_market_variants=include_market_query_variants)
        aux = self._expand_query_terms(aux, include_market_variants=include_market_query_variants)

        # Contract-aligned identity terms are authoritative.  The original LLM
        # hints are preserved in ``original_strategy_hints`` for audit, but they
        # may contain a family menu such as coal/coke/anthracite/LPG/propane.
        # Treating that menu as an AND gate prunes every valid database
        # candidate, so only the normalized provider-family profile drives the
        # hard identity gate.
        authoritative_required = [
            str(x).strip() for x in (hints.get("required_identity_terms") or []) if str(x).strip()
        ]
        original_required = [
            str(x).strip() for x in (original_hints.get("required_identity_terms") or []) if str(x).strip()
        ]
        if family in {"generic_material_supply", "commodity_chemical_supply", "metal_or_metal_catalyst_supply"}:
            authoritative_required.extend(original_required)
        required_identity_terms = dedupe(authoritative_required)
        raw_forbidden_identity_terms = dedupe(
            [str(x).strip() for x in (hints.get("forbidden_identity_terms") or []) if str(x).strip()]
            + [str(x).strip() for x in (original_hints.get("forbidden_identity_terms") or []) if str(x).strip()]
        )
        forbidden_identity_terms = self._sanitize_forbidden_identity_terms(
            raw_forbidden_identity_terms,
            required_terms=required_identity_terms,
            positive_terms=[
                target_reference_product or "",
                *preferred,
                *primary,
                *aux,
                *[str(x).strip() for x in (original_hints.get("search_queries") or []) if str(x).strip()],
                *[str(x).strip() for x in (original_hints.get("fallback_queries") or []) if str(x).strip()],
            ],
        )

        return RetrievalContract(
            primary_queries=dedupe(primary),
            auxiliary_queries=dedupe(aux),
            target_reference_product=target_reference_product,
            target_semantic_family=family,
            provider_family_contract=provider_contract,
            provider_family_hint_profile=hint_profile,
            primary_family=provider_contract.get("primary_family"),
            secondary_family=provider_contract.get("secondary_family"),
            route_type=provider_contract.get("route_type"),
            canonical_targets=dedupe([str(x).strip() for x in canonical_targets if str(x).strip()]),
            retrieval_queries=dedupe([str(x).strip() for x in retrieval_queries if str(x).strip()]),
            unit_dimensions=dedupe([str(x).strip() for x in (provider_contract.get("unit_dimensions") or []) if str(x).strip()]),
            direct_allowed=bool(provider_contract.get("direct_allowed", True)),
            unknown_fallback=bool(provider_contract.get("unknown_fallback")),
            aggregate_flow=bool(provider_contract.get("aggregate_flow")),
            aggregate_proxy_policy=provider_contract.get("aggregate_proxy_policy"),
            exact_aggregate_provider_terms=dedupe([str(x).strip() for x in (provider_contract.get("exact_aggregate_provider_terms") or []) if str(x).strip()]),
            component_proxy_terms=dedupe([str(x).strip() for x in (provider_contract.get("component_proxy_terms") or []) if str(x).strip()]),
            central_proxy_strategy=provider_contract.get("central_proxy_strategy"),
            sensitivity_proxy_candidates=dedupe([str(x).strip() for x in (provider_contract.get("sensitivity_proxy_candidates") or []) if str(x).strip()]),
            required_identity_terms=required_identity_terms,
            forbidden_identity_terms=forbidden_identity_terms,
            proxy_allowed=bool(hints.get("proxy_allowed", False)),
        )

    def _ontology_candidate_gate(
        self,
        *,
        contract: RetrievalContract,
        ctx: MappingRecordContext,
        name: str,
        ref: str,
        unit: str,
        loc: str | None = None,
    ) -> tuple[bool, list[str], dict[str, Any]]:
        provider_contract = dict(contract.provider_family_contract or {})
        audit: dict[str, Any] = {}

        if contract.route_type in {ROUTE_BIOSPHERE_FLOW, ROUTE_STRUCTURAL_OUTPUT}:
            return False, [f"ontology_retrieval_gate:route_not_technosphere_provider:{contract.route_type}"], {
                "status": "route_blocked_before_provider_retrieval",
                "contract": provider_contract,
            }

        flow_type = self._norm(ctx.flow_type)
        if "waste_output" in flow_type or "output" in flow_type:
            return False, [f"ontology_retrieval_gate:non_provider_output_flow_type:{ctx.flow_type}"], {
                "status": "non_provider_output_flow_type",
                "contract": provider_contract,
            }

        allowed_dims = {self._norm(x) for x in (contract.unit_dimensions or []) if self._norm(x)}
        candidate_dim = unit_dimension(unit)
        if allowed_dims and candidate_dim not in allowed_dims and "unknown" not in allowed_dims:
            return False, [f"ontology_retrieval_gate:unit_dimension_mismatch:{candidate_dim}"], {
                "status": "unit_dimension_mismatch",
                "candidate_unit_dimension": candidate_dim,
                "allowed_unit_dimensions": sorted(allowed_dims),
                "contract": provider_contract,
            }

        if self._norm(contract.target_semantic_family) == "source_alignment_avoided_product_credit":
            profile = provider_contract.get("source_credit_identity_profile") if isinstance(provider_contract, dict) else {}
            source_audit = source_credit_candidate_audit(
                profile if isinstance(profile, dict) else {},
                candidate_name=name,
                reference_product=ref,
                unit=unit,
            )
            audit["source_credit_identity_audit"] = source_audit
            if not source_audit.get("ok"):
                return False, [
                    "ontology_retrieval_gate:" + str(source_audit.get("status") or "source_credit_identity_mismatch")
                ], audit
            return True, [
                "ontology_retrieval_gate:source_alignment_credit_identity_match",
                "source_credit_family:" + str(source_audit.get("credit_family") or "unknown"),
            ], audit

        candidate = {
            "candidate_name": f"{name} | {ref} | Brightway",
            "activity_name": name,
            "reference_product_name": ref,
            "reference_product": ref,
            "reference_unit": unit,
            "unit": unit,
            "location": loc,
        }
        compat = check_provider_family_compatibility(
            candidate,
            provider_contract,
            record=self._record_view(ctx),
        )
        audit["provider_family_compatibility"] = compat
        if not compat.get("compatible"):
            return False, [
                "ontology_retrieval_gate:" + str(compat.get("status") or "incompatible")
            ] + list(compat.get("reasons") or []), audit

        reasons = ["ontology_retrieval_gate:" + str(compat.get("status") or "compatible")]
        reasons.extend(list(compat.get("reasons") or []))
        if contract.route_type == ROUTE_UNKNOWN_REVIEW or contract.unknown_fallback or contract.direct_allowed is False:
            reasons.append("ontology_retrieval_gate:review_only_non_direct_family")
        return True, reasons, audit

    def _non_direct_contract_metadata(self, contract: RetrievalContract) -> dict[str, Any]:
        if not (contract.route_type == ROUTE_UNKNOWN_REVIEW or contract.unknown_fallback or contract.direct_allowed is False or contract.aggregate_flow):
            return {}
        risk = "high" if contract.route_type == ROUTE_UNKNOWN_REVIEW or contract.unknown_fallback or contract.aggregate_flow else "medium"
        if contract.aggregate_flow:
            manual_review_reason = "aggregate LCI flow requires an exact aggregate provider or reviewed component proxy"
        elif contract.route_type == ROUTE_UNKNOWN_REVIEW or contract.unknown_fallback:
            manual_review_reason = "unknown-but-typed ontology fallback requires review"
        else:
            manual_review_reason = "ontology family does not allow direct low-risk mapping"
        return {
            "ontology_review_only": True,
            "needs_attention": True,
            "risk_level": risk,
            "manual_review_reason": manual_review_reason,
            "attention_reason": "aggregate_flow_review_proxy" if contract.aggregate_flow else "ontology_review_only_non_direct_family",
            "required_human_check": True,
            "runnable_proxy_candidate": True,
            "aggregate_flow": bool(contract.aggregate_flow),
            "aggregate_proxy_policy": contract.aggregate_proxy_policy,
            "exact_aggregate_provider_terms": list(contract.exact_aggregate_provider_terms or []),
            "component_proxy_terms": list(contract.component_proxy_terms or []),
            "central_proxy_strategy": contract.central_proxy_strategy,
            "sensitivity_proxy_candidates": list(contract.sensitivity_proxy_candidates or []),
        }

    def _market_bonus(self, name: str, require_market_dataset: bool) -> float:
        name_l = self._norm(name)
        is_market = "market for" in name_l or "market group for" in name_l
        if require_market_dataset and is_market:
            return 30.0
        if require_market_dataset and not is_market:
            return -20.0
        if is_market:
            return 8.0
        return 0.0

    def _commodity_market_preference_bonus(self, contract: RetrievalContract, name: str, ref: str) -> tuple[float, list[str]]:
        """Prefer market supply when an exact commodity market exists.

        Production datasets remain valid fallbacks, but for commodity chemicals,
        metals, fuels, water, and utilities the market dataset is normally the
        correct provider for an LCI input row.
        """
        family = self._norm(contract.target_semantic_family)
        if family not in {
            "commodity_chemical_supply",
            "metal_or_metal_catalyst_supply",
            "catalyst_or_process_reagent_supply",
            "fuel_or_energy_carrier_supply",
            "industrial_gas_supply",
            "water_supply",
        }:
            return 0.0, []
        n = self._norm(name)
        target = self._norm(contract.target_reference_product)
        ref_l = self._norm(ref)
        is_market = n.startswith(("market for ", "market group for "))
        if is_market and (not target or target == ref_l or target in ref_l or ref_l in target):
            return 350.0, ["commodity_market_preference:exact_or_compatible_market_supply"]
        if is_market:
            return 120.0, ["commodity_market_preference:market_supply"]
        if " production" in n or n.endswith("production") or n.startswith("production of "):
            return -60.0, ["commodity_market_preference:production_dataset_fallback_penalty"]
        return 0.0, []

    def _location_bonus(self, location: str | None) -> tuple[float, list[str], dict[str, Any]]:
        return self.geography_policy.score_location(location)

    def _text(self, ds: Any) -> tuple[str, str, str, str, str]:
        name = str(ds.get("name") or "")
        ref = str(ds.get("reference product") or ds.get("reference_product") or "")
        unit = str(ds.get("unit") or "")
        loc = str(ds.get("location") or "")
        code = ds.key[1]
        return name, ref, unit, loc, code

    def _lexical_score(self, query: str, name: str, ref: str, *, exact_weight: float, token_weight: float) -> float:
        q = self._norm(query)
        n = self._norm(name)
        r = self._norm(ref)
        if not q:
            return 0.0

        score = 0.0
        if q == r:
            score += exact_weight
        if q == n:
            score += exact_weight * 0.9
        if r.startswith(q):
            score += exact_weight * 0.4
        if n.startswith(q):
            score += exact_weight * 0.35
        if q in r:
            score += exact_weight * 0.22
        if q in n:
            score += exact_weight * 0.18

        qt = set(self._tokenize(q))
        nt = set(self._tokenize(f"{n} {r}"))
        score += len(qt & nt) * token_weight
        return score

    def _semantic_prefilter_penalty(self, family: str | None, name: str, ref: str, unit: str) -> tuple[float, list[str]]:
        text = self._norm(f"{name} || {ref}")
        unit_l = self._norm(unit)
        score = 0.0
        reasons: list[str] = []

        if family == "inorganic_fertilizer_supply":
            if any(x in text for x in ["planting with starter fertiliser", "fertilising, by rig fertiliser"]):
                score -= 220.0
                reasons.append("family_prefilter:service_instead_of_material_supply")
            if any(x in text for x in ["packaging, for fertilisers", "packaging, for fertilisers or pesticides"]):
                score -= 220.0
                reasons.append("family_prefilter:packaging_instead_of_material_supply")
            if unit_l == "hectare":
                score -= 200.0
                reasons.append("family_prefilter:hectare_service_unit_penalty")
            if "npk (" in text:
                score -= 120.0
                reasons.append("family_prefilter:compound_fertilizer_vs_single_nutrient_target")
            if "phosphoric acid factory" in text:
                score -= 180.0
                reasons.append("family_prefilter:factory_dataset_vs_material_market")
            if "phosphoric acid, fertiliser grade" in text:
                score -= 90.0
                reasons.append("family_prefilter:upstream_intermediate_vs_target_nutrient_market")

        if family == "freight_transport_service":
            if any(x in text for x in ["refrigeration machine", "reefer", "freezing", "cooling"]):
                score -= 140.0
                reasons.append("family_prefilter:cold_chain_not_plain_freight")

        return score, reasons

    def _semantic_hard_gate(
        self,
        *,
        family: str | None,
        target_reference_product: str | None,
        require_market_dataset: bool,
        name: str,
        ref: str,
        unit: str,
        preferred_patterns: list[str],
        required_identity_terms: list[str] | None = None,
        source_credit_identity_profile: dict[str, Any] | None = None,
    ) -> tuple[bool, list[str]]:
        """Reject semantically invalid candidates before geography is considered.

        Geography is a tie-breaker among candidates with a valid identity/type/mode.
        It must not rescue candidates such as rail/ship for road freight, wrong-cation compounds for a
        named inorganic material, or process/by-product datasets when a market
        commodity supply is required.
        """
        text = self._norm(f"{name} || {ref}")
        n = self._norm(name)
        target = self._norm(target_reference_product)
        is_market = n.startswith("market for ") or n.startswith("market group for ")

        if family == "freight_transport_service":
            # N60_CONTRACT_CONSUMING_CATEGORY_RETRIEVAL_V1
            has_transport = "transport" in text
            has_freight = "freight" in text
            required_terms_for_mode = [self._norm(x) for x in (required_identity_terms or [])]
            requires_pipeline = any(x in required_terms_for_mode for x in ["pipeline", "pipe line"])
            if requires_pipeline and not (has_transport and "pipeline" in text):
                return False, ["semantic_hard_gate:not_pipeline_transport_service"]
            if not requires_pipeline and not (has_transport and has_freight):
                return False, ["semantic_hard_gate:not_freight_transport_service"]

            if unit_dimension(unit) != "transport_service":
                return False, ["semantic_hard_gate:provider_unit_not_transport_service"]

            required_terms = required_terms_for_mode
            required_modes = []
            if any(x in required_terms for x in ["rail", "railway", "train"]):
                required_modes.append("rail")
            if any(x in required_terms for x in ["barge", "inland waterway", "inland waterways", "waterway", "waterways"]):
                required_modes.append("barge")
            if any(x in required_terms for x in ["lorry", "truck", "road"]):
                required_modes.append("lorry")
            if any(x in required_terms for x in ["ship", "sea", "ocean", "marine"]):
                required_modes.append("ship")
            if any(x in required_terms for x in ["pipeline", "pipe line"]):
                required_modes.append("pipeline")
            if any(x in required_terms for x in ["air", "aircraft"]):
                required_modes.append("air")

            for mode in required_modes:
                if not candidate_covers_transport_mode(mode, text):
                    return False, [f"semantic_hard_gate:transport_mode_mismatch_required_{mode}"]

        # N62B_SOURCE_CREDIT_RETRIEVAL_PROFILE_V1
        if family == "source_alignment_avoided_product_credit":
            # Source-credit candidates are judged by configured source-credit
            # identity terms and provider unit, not by exact target phrase.
            profile = dict(source_credit_identity_profile or {})
            if not profile:
                profile = {
                    "credit_family": "legacy_source_credit",
                    "required_identity_terms": list(required_identity_terms or []),
                    "identity_alternatives": [[x] for x in list(required_identity_terms or [])],
                    "allowed_unit_dimensions": [],
                }
            source_audit = source_credit_candidate_audit(
                profile,
                candidate_name=name,
                reference_product=ref,
                unit=unit,
            )
            if not source_audit.get("ok") and str(source_audit.get("status")) == "source_credit_identity_mismatch":
                return False, ["semantic_hard_gate:source_credit_identity_mismatch"]
            if any(x in text for x in ["transport", "sewage", "waste treatment", "equipment", "infrastructure"]):
                return False, ["semantic_hard_gate:source_credit_wrong_provider_domain"]
            return True, []

        if family == "generic_material_supply":
            ok, identity_reasons = material_identity_gate(target, name, ref)
            if not ok:
                return False, ["semantic_hard_gate:material_identity_mismatch", *identity_reasons]

            if require_market_dataset and not is_market:
                return False, ["semantic_hard_gate:market_dataset_required_for_generic_material"]

        return True, []

    def _family_specific_hard_bonus(self, family: str | None, name: str, ref: str, unit: str) -> tuple[float, list[str]]:
        text = self._norm(f"{name} || {ref}")
        n = self._norm(name)
        score = 0.0
        reasons: list[str] = []
        if family == "freight_transport_service":
            # N60_CONTRACT_CONSUMING_CATEGORY_RETRIEVAL_V1
            if "transport" in text and "freight" in text:
                if "lorry" in text or "truck" in text:
                    score += 650.0
                    reasons.append("family_hard_bonus:lorry_freight_transport")
                elif "train" in text or "rail" in text or "railway" in text:
                    score += 650.0
                    reasons.append("family_hard_bonus:rail_or_train_freight_transport")
                elif "barge" in text or "inland waterway" in text or "inland waterways" in text:
                    score += 650.0
                    reasons.append("family_hard_bonus:barge_or_inland_waterway_freight_transport")
                elif "ship" in text or "sea" in text or "ocean" in text:
                    score += 500.0
                    reasons.append("family_hard_bonus:ship_or_sea_freight_transport")
                elif "aircraft" in text or "air freight" in text:
                    score += 500.0
                    reasons.append("family_hard_bonus:air_freight_transport")
        # N62B_SOURCE_CREDIT_RETRIEVAL_PROFILE_V1
        if family == "source_alignment_avoided_product_credit":
            if n.startswith("market for ") or n.startswith("market group for "):
                score += 160.0
                reasons.append("family_hard_bonus:source_credit_market_dataset")
            if "protein feed" in text:
                score += 90.0
                reasons.append("family_bonus:source_credit_feed_market_identity")
            elif "energy feed" in text or "maize grain, feed" in text or "soybean meal" in text or "wheat grain, feed" in text:
                score += 70.0
                reasons.append("family_bonus:source_credit_feed_product_identity")

        if family == "generic_material_supply":
            if n.startswith("market for ") or n.startswith("market group for "):
                score += 220.0
                reasons.append("family_hard_bonus:generic_material_market_dataset")
        return score, reasons

    def _exact_target_channel(self, contract: RetrievalContract, name: str, ref: str) -> tuple[float, list[str]]:
        score = 0.0
        reasons: list[str] = []
        target = self._norm(contract.target_reference_product)
        n = self._norm(name)
        r = self._norm(ref)
        if not target:
            return score, reasons

        if r == target:
            score += 10000.0
            reasons.append("retrieval_channel:exact_target_reference_hard_priority")
            return score, reasons
        if n == target:
            score += 8000.0
            reasons.append("retrieval_channel:exact_target_name_hard_priority")
            return score, reasons
        if target in r:
            score += 120.0
            reasons.append("retrieval_channel:partial_target_reference")
        return score, reasons

    def _exact_anchor_channel(self, contract: RetrievalContract, name: str, ref: str) -> tuple[float, list[str]]:
        score = 0.0
        reasons: list[str] = []
        n = self._norm(name)
        r = self._norm(ref)

        for q in contract.primary_queries + contract.auxiliary_queries[:4]:
            qq = self._norm(q)
            if not qq:
                continue
            if qq == r:
                score += 300.0
                reasons.append(f"retrieval_channel:exact_anchor_ref:{q}")
            elif qq == n:
                score += 220.0
                reasons.append(f"retrieval_channel:exact_anchor_name:{q}")
        return score, reasons

    def _aggregate_proxy_role_tags(self, contract: RetrievalContract, name: str, ref: str) -> tuple[float, list[str]]:
        if not contract.aggregate_flow:
            return 0.0, []
        text = self._norm(f"{name} || {ref}")
        reasons: list[str] = []
        exact_hits = [term for term in contract.exact_aggregate_provider_terms if self._norm(term) and self._norm(term) in text]
        component_hits = [term for term in contract.component_proxy_terms if self._norm(term) and self._norm(term) in text]
        if exact_hits:
            reasons.append("aggregate_proxy_role:generic_aggregate_provider:" + ",".join(exact_hits[:4]))
        if component_hits:
            reasons.append("aggregate_proxy_role:component_proxy:" + ",".join(component_hits[:4]))
        if not exact_hits and not component_hits:
            reasons.append("aggregate_proxy_role:no_aggregate_or_component_identity")
        return 0.0, reasons

    def _aggregate_proxy_priority_bonus(self, contract: RetrievalContract, name: str, ref: str) -> tuple[float, list[str]]:
        """Deprecated compatibility wrapper.

        Aggregate provider role is audit metadata, not a central-proxy ranking
        rule. The selector LLM should choose among family-compatible candidates
        using the role tags and flow context.
        """
        score, reasons = self._aggregate_proxy_role_tags(contract, name, ref)
        if reasons:
            reasons.append("aggregate_proxy_priority:disabled_llm_selects_central_proxy")
        return score, reasons

    def _aggregate_proxy_candidate_metadata(self, contract: RetrievalContract, name: str, ref: str) -> dict[str, Any]:
        if not contract.aggregate_flow:
            return {}
        text = self._norm(f"{name} || {ref}")
        exact_hits = [term for term in contract.exact_aggregate_provider_terms if self._norm(term) and self._norm(term) in text]
        component_hits = [term for term in contract.component_proxy_terms if self._norm(term) and self._norm(term) in text]
        if component_hits:
            role = "component_proxy"
        elif exact_hits:
            role = "generic_aggregate_provider"
        else:
            role = "unmatched_aggregate_provider"
        return {
            "aggregate_proxy_role": role,
            "aggregate_exact_provider_hits": exact_hits,
            "aggregate_component_proxy_hits": component_hits,
            "aggregate_role_is_ranking_priority": False,
        }

    def _family_specific_bonus(self, family: str | None, name: str, ref: str, unit: str) -> tuple[float, list[str]]:
        text = self._norm(f"{name} || {ref}")
        unit_l = self._norm(unit)
        score = 0.0
        reasons: list[str] = []

        if family == "inorganic_fertilizer_supply":
            if "fertiliser" in text or "fertilizer" in text:
                score += 40.0
                reasons.append("family_bonus:fertiliser_text")
            if "inorganic" in text:
                score += 60.0
                score += 60.0
                reasons.append("family_bonus:inorganic_text")
            if unit_l == "kilogram":
                score += 12.0
                reasons.append("family_bonus:mass_unit")

        if family == "active_ingredient_market_supply":
            if "market for" in text:
                score += 20.0
                reasons.append("family_bonus:market_supply")

        if family == "generic_material_supply":
            if looks_like_bulk_mineral_or_ph_regulator(text) and any(
                x in text for x in ["soil ph raising agent", "limestone", "liming agent"]
            ):
                score += 120.0
                reasons.append("family_bonus:bulk_mineral_or_liming_semantics")

        return score, reasons

    # N63_CONTRACT_FIRST_RETRIEVAL_SELECTOR_PROVIDER_ROOT_V1
    def _contract_first_identity_bonus(self, contract: RetrievalContract, name: str, ref: str) -> tuple[float, list[str]]:
        """Prioritize semantic identity before lexical descriptors/geography.

        Reference-product identity outranks activity-name token overlap and
        weak descriptors such as powder, market, and production.
        """
        reasons: list[str] = []
        score = 0.0
        required = [self._norm(x) for x in (contract.required_identity_terms or []) if self._norm(x)]
        ref_text = self._norm(ref)
        name_text = self._norm(name)
        full_text = self._norm(f"{name} || {ref}")

        if contract.target_semantic_family != "generic_material_supply":
            return 0.0, []

        if required:
            if self._all_identity_terms_present(required, ref_text):
                score += 1000.0
                reasons.append("n63_contract_first_identity:all_required_terms_in_reference_product")
            elif self._all_identity_terms_present(required, full_text):
                # Identity appears somewhere, but not in reference product.
                # This is intentionally weaker than reference-product identity.
                score += 180.0
                reasons.append("n63_contract_first_identity:all_required_terms_only_in_activity_or_full_text")

        covered, equiv_reasons = self._mapping_contract_equivalent_identity_terms(
            contract=contract,
            required=required,
            candidate_text=full_text,
            candidate_name=name_text,
            candidate_ref=ref_text,
        )
        if required and set(required).issubset(covered):
            score += 1100.0
            reasons.append("n63_contract_first_identity:reference_product_synonym_equivalence")
            reasons.extend(equiv_reasons)

        target = self._norm(contract.target_reference_product)
        if target and self._identity_term_present(target, ref_text):
            score += 1200.0
            reasons.append("n63_contract_first_identity:target_reference_product_exact_or_phrase_in_reference_product")

        return score, reasons

    def _compound_identity_bonus(self, contract: RetrievalContract, name: str, ref: str) -> tuple[float, list[str]]:
        target = self._norm(contract.target_reference_product)
        text = self._norm(f"{name} || {ref}")
        if not target:
            return 0.0, []
        score, reasons = identity_overlap_score(target, text)
        # Keep this channel bounded; exact target channel already handles hard priority.
        if score > 0:
            score = min(score, 300.0)
        return score, [r.replace("material_identity:", "compound_identity:") for r in reasons]






    # N58C2_MAPPING_CONTRACT_IDENTITY_EQUIVALENCE_V1

    def _mapping_contract_equivalent_identity_terms(
        self,
        contract: RetrievalContract,
        required: list[str],
        candidate_text: str,
        candidate_name: str | None = None,
        candidate_ref: str | None = None,
    ) -> tuple[set[str], list[str]]:
        """Return required identity terms covered by accepted industrial synonyms.

        N63 root rule:
        For product identity, reference product is decisive. Activity-name
        overlap is not enough for multi-output datasets. This prevents:
          soda production | sodium bicarbonate
        from satisfying a sodium-carbonate/soda-ash target only because the
        activity name contains "soda production".
        """
        req = {self._norm(x) for x in required if self._norm(x)}
        target = self._norm(contract.target_reference_product)
        text = self._norm(candidate_text)
        name_text = self._norm(candidate_name)
        ref_text = self._norm(candidate_ref)

        # Prefer reference-product identity. Fall back to full text only when
        # reference product is unavailable.
        identity_text = ref_text or text

        covered: set[str] = set()
        reasons: list[str] = []

        rules = [
            {
                "id": "sodium_carbonate__soda_ash",
                "required_terms": {"sodium", "carbonate"},
                "target_patterns": [
                    "sodium carbonate",
                    "soda ash",
                    "soda ash light",
                    "soda ash dense",
                ],
                "candidate_patterns": [
                    "soda ash",
                    "soda production, solvay process",
                    "market for soda ash",
                    "modified solvay process",
                    "hou's process",
                ],
            },
            {
                "id": "sodium_hydroxide__caustic_soda",
                "required_terms": {"sodium", "hydroxide"},
                "target_patterns": [
                    "sodium hydroxide",
                    "caustic soda",
                ],
                "candidate_patterns": [
                    "caustic soda",
                    "sodium hydroxide",
                    "market for sodium hydroxide",
                ],
            },
            {
                "id": "calcium_oxide__quicklime",
                "required_terms": {"calcium", "oxide"},
                "target_patterns": [
                    "calcium oxide",
                    "quicklime",
                ],
                "candidate_patterns": [
                    "quicklime",
                    "calcium oxide",
                    "market for quicklime",
                ],
            },
            {
                "id": "calcium_hydroxide__slaked_lime",
                "required_terms": {"calcium", "hydroxide"},
                "target_patterns": [
                    "calcium hydroxide",
                    "slaked lime",
                    "hydrated lime",
                ],
                "candidate_patterns": [
                    "slaked lime",
                    "hydrated lime",
                    "calcium hydroxide",
                    "market for calcium hydroxide",
                ],
            },
            {
                "id": "pta__purified_terephthalic_acid",
                "required_terms": {"pta"},
                "target_patterns": [
                    "pta",
                    "purified terephthalic acid",
                    "terephthalic acid",
                ],
                "candidate_patterns": [
                    "purified terephthalic acid",
                    "terephthalic acid",
                    "market for purified terephthalic acid",
                ],
            },
            {
                "id": "meg__ethylene_glycol",
                "required_terms": {"ethylene", "glycol"},
                "target_patterns": [
                    "meg",
                    "monoethylene glycol",
                    "ethylene glycol",
                ],
                "candidate_patterns": [
                    "ethylene glycol",
                    "monoethylene glycol",
                    "market for ethylene glycol",
                ],
            },
            {
                "id": "px__paraxylene",
                "required_terms": {"paraxylene"},
                "target_patterns": [
                    "px",
                    "p-xylene",
                    "paraxylene",
                ],
                "candidate_patterns": [
                    "paraxylene",
                    "p-xylene",
                    "market for paraxylene",
                ],
            },
            {
                "id": "lpg__liquefied_petroleum_gas_or_propane",
                "required_terms": {"lpg"},
                "target_patterns": [
                    "lpg",
                    "liquefied petroleum gas",
                    "propane",
                ],
                "candidate_patterns": [
                    "liquefied petroleum gas",
                    "liquified petroleum gas",
                    "propane",
                    "market for liquefied petroleum gas",
                    "market group for liquefied petroleum gas",
                    "market for propane",
                ],
            },
        ]

        for rule in rules:
            terms = set(rule["required_terms"])
            required_matches = terms.issubset(req)
            target_matches = any(self._identity_term_present(p, target) for p in rule["target_patterns"])

            # N63: candidate synonym must be represented in reference product
            # identity where possible, not merely in activity name.
            candidate_matches = any(self._identity_term_present(p, identity_text) for p in rule["candidate_patterns"])

            if (required_matches or target_matches) and candidate_matches:
                covered.update(terms)
                reasons.append(
                    "mapping_contract_equivalent_identity:"
                    + str(rule["id"])
                )

        return covered, reasons


    def _mapping_contract_identity_gate(self, contract: RetrievalContract, name: str, ref: str) -> tuple[bool, list[str]]:
        text = self._norm(f"{name} || {ref}")
        identity_text = self._norm(ref if (ref and self._reference_product_should_anchor_identity(contract)) else f"{name} || {ref}")
        reasons: list[str] = []

        for bad in list(contract.forbidden_identity_terms or []):
            bad_l = self._norm(bad)
            if bad_l and self._identity_term_present(bad_l, text):
                return False, [f"mapping_contract_forbidden_identity_term:{bad}"]

        required = [self._norm(x) for x in list(contract.required_identity_terms or []) if self._norm(x)]
        if required:
            # For named chemicals/materials, required identity anchors remain a hard gate.
            # N58C2 adds explicit accepted synonym equivalences, e.g.
            # sodium carbonate == soda ash, without weakening unrelated compounds.
            # N63: identity terms are token/phrase-boundary matched.
            # Substrings such as carbonate inside percarbonate/bicarbonate do
            # not satisfy the carbonate identity term.
            missing = [x for x in required if not self._identity_term_present(x, identity_text)]
            if missing:
                covered, equivalence_reasons = self._mapping_contract_equivalent_identity_terms(
                    contract=contract,
                    required=required,
                    candidate_text=identity_text,
                    candidate_name=name,
                    candidate_ref=ref,
                )
                unresolved_missing = [x for x in missing if x not in covered]
                if unresolved_missing:
                    # N60_CONTRACT_CONSUMING_CATEGORY_RETRIEVAL_V1
                    category_covered, category_reasons = equivalent_required_identity_terms(
                        semantic_family=contract.target_semantic_family,
                        required_terms=unresolved_missing,
                        candidate_text=text,
                    )
                    if category_covered:
                        unresolved_missing = [x for x in unresolved_missing if x not in category_covered]
                        reasons.extend(category_reasons)

                # N62B_SOURCE_CREDIT_RETRIEVAL_PROFILE_V1
                if unresolved_missing and contract.target_semantic_family == "source_alignment_avoided_product_credit":
                    profile = contract.provider_family_contract.get("source_credit_identity_profile") if isinstance(contract.provider_family_contract, dict) else {}
                    source_audit = source_credit_candidate_audit(
                        profile if isinstance(profile, dict) else {},
                        candidate_name=name,
                        reference_product=ref,
                        unit="",
                    )
                    if source_audit.get("ok"):
                        unresolved_missing = []
                        reasons.append("source_credit_identity_equivalence:" + str(source_audit.get("credit_family") or "configured_identity"))

                if unresolved_missing:
                    target_l = self._norm(contract.target_reference_product)
                    for missing_term in list(unresolved_missing):
                        proxies = {
                            "pta": ("purified terephthalic acid", "terephthalic acid"),
                            "isophthalic acid": ("purified terephthalic acid", "terephthalic acid"),
                            "koh": ("potassium hydroxide",),
                            "naoh": ("sodium hydroxide",),
                            "secondary": ("post-consumer", "post consumer", "scrap", "recovered"),
                            "fluoride salt": ("cryolite",),
                            "fluoride": ("cryolite",),
                            "refrigerant": ("refrigerant r134a", "refrigerant r-134a", "r134a", "r-134a"),
                            "residual oil": ("heavy fuel oil", "fuel oil"),
                            "water": ("tap water", "water"),
                            "fresh water": ("tap water", "water"),
                            "deionized water": ("tap water", "water"),
                            "deionised water": ("tap water", "water"),
                            "deinking pulp": ("deinked pulp", "deinked pulp, wet lap"),
                            "silica gel": ("activated silica",),
                            "sio2": ("activated silica", "silica sand"),
                            "silicon dioxide": ("activated silica", "silica sand"),
                            "silica support": ("activated silica",),
                            "silica adsorbent": ("activated silica",),
                        }.get(missing_term, ())
                        if proxies and any(self._identity_term_present(proxy, identity_text) for proxy in proxies):
                            unresolved_missing = [x for x in unresolved_missing if x != missing_term]
                            reasons.append(f"mapping_contract_functional_proxy_equivalence:{missing_term}")

                if unresolved_missing:
                    return False, [
                        "mapping_contract_missing_required_identity_terms:"
                        + ",".join(unresolved_missing)
                    ]
                reasons.extend(equivalence_reasons)

            present_required = [x for x in required if self._identity_term_present(x, identity_text)]
            reasons.extend([f"mapping_contract_required_identity_term:{x}" for x in present_required])

        return True, reasons

    def _proxy_family_fallback_candidates(
        self,
        db: Any,
        ctx: MappingRecordContext,
        strategy: StrategyResult,
        contract: RetrievalContract,
        *,
        require_market: bool,
    ) -> list[tuple[float, Candidate]]:
        """Config-driven, LLM-assisted proxy-family fallback retrieval.

        This replaces flow-name-specific fallback patches. The flow is first
        classified into a reusable proxy family, then candidate datasets are
        searched and validated against family-level required/forbidden terms.
        """
        registry = load_proxy_family_registry()
        proxy_classifier_use_llm = os.environ.get(
            "LLM_LCA_DISABLE_LEGACY_MAPPING_FRONTEND", ""
        ).strip().lower() not in {"1", "true", "yes", "y", "on"}
        classification = registry.classify(
            record=ctx,
            strategy=strategy,
            contract=contract,
            use_llm=proxy_classifier_use_llm,
        )

        if not classification.proxy_allowed or not classification.proxy_family:
            return []

        family = registry.family(classification.proxy_family)
        if not family:
            return []

        configured_terms = [self._norm(x) for x in family.get("search_terms", []) if self._norm(x)]
        dynamic_terms = [
            self._norm(x)
            for x in (
                list((strategy.strategy_hints or {}).get("proxy_search_terms") or [])
                + list(contract.primary_queries or [])
                + [ctx.canonical_flow_name, ctx.raw_flow_name]
            )
            if self._norm(x)
        ]
        # The family defines the search space; the current flow name adds a
        # category-bounded exact-identity anchor. This avoids one-off fallback
        # code while still allowing exact database hits for arbitrary LCI names.
        search_terms = []
        seen_terms = set()
        for term in configured_terms + dynamic_terms:
            if term and term not in seen_terms:
                search_terms.append(term)
                seen_terms.add(term)
        if not search_terms:
            return []

        acceptance_state = str(family.get("acceptance_state") or "manual_review_conservative_accept")
        risk_level = str(family.get("risk_level") or "high")
        manual_review_reason = str(family.get("manual_review_reason") or "Proxy-family candidate requires manual review.")

        out: list[tuple[float, Candidate]] = []

        for ds in db:
            name, ref, unit, loc, code = self._text(ds)
            name_l = self._norm(name)
            ref_l = self._norm(ref)
            candidate_text = self._norm(f"{name} || {ref}")

            if not any(term in candidate_text for term in search_terms):
                continue

            identity_ok, identity_reasons = self._mapping_contract_identity_gate(contract, name, ref)
            if not identity_ok:
                continue

            ontology_ok, ontology_reasons, ontology_audit = self._ontology_candidate_gate(
                contract=contract,
                ctx=ctx,
                name=name,
                ref=ref,
                unit=unit,
                loc=loc,
            )
            if not ontology_ok:
                continue

            ok, match_reasons = registry.candidate_matches_family(
                family_name=classification.proxy_family,
                candidate_name=name,
                reference_product=ref,
            )
            if not ok:
                continue

            is_market = name_l.startswith(("market for ", "market group for "))
            score = 1200.0
            reasons = [
                f"proxy_family:{classification.proxy_family}",
                f"classification_source:{classification.source}",
                f"classification_confidence:{classification.confidence}",
            ]
            reasons.extend(match_reasons)
            reasons.extend(identity_reasons)

            if is_market:
                score += 100.0
                reasons.append("proxy_family:market_dataset_preferred")

            if any(term == ref_l for term in search_terms):
                score += 140.0
                reasons.append("proxy_family:exact_reference_product_search_term")
            elif any(term in ref_l for term in search_terms):
                score += 80.0
                reasons.append("proxy_family:reference_product_contains_search_term")

            if any(term in name_l for term in search_terms):
                score += 50.0
                reasons.append("proxy_family:activity_name_contains_search_term")

            if self._norm(unit) in {"kilogram", "kg"}:
                score += 10.0
                reasons.append("proxy_family:mass_unit")

            loc_score, loc_reasons, loc_audit = self._location_bonus(loc)
            score += loc_score
            reasons.extend(loc_reasons)

            meta = {
                "retrieval_channel": "proxy_family_fallback",
                "proxy_family": classification.proxy_family,
                "proxy_family_label": family.get("label"),
                "proxy_family_source": classification.source,
                "proxy_family_confidence": classification.confidence,
                "proxy_family_reason": classification.reason,
                "llm_proxy_classifier_used": classification.llm_used,
                "strategy_name": strategy.strategy_name,
                "needs_attention": bool(family.get("manual_review_required", True)),
                "risk_level": risk_level,
                "manual_review_reason": manual_review_reason,
                "retrieval_reasons": reasons,
                "ontology_retrieval_gate_reasons": ontology_reasons,
                "ontology_retrieval_gate_audit": ontology_audit,
                "geography_audit": dict(loc_audit),
            }

            if acceptance_state == "proxy_review_accept":
                meta["runnable_proxy_candidate"] = True
                meta["attention_reason"] = "proxy_family_match"
                source = "brightway_proxy_family_fallback"
            elif acceptance_state == "direct_or_conservative_accept":
                # If the candidate reference product exactly matches the raw/canonical flow,
                # downstream closure can direct-accept it generically; otherwise conservative.
                raw_l = self._norm(ctx.raw_flow_name or ctx.canonical_flow_name)
                canonical_l = self._norm(ctx.canonical_flow_name)
                if ref_l and ref_l in {raw_l, canonical_l}:
                    meta["runnable_direct_candidate"] = True
                    meta["needs_attention"] = False
                    meta["risk_level"] = ""
                    meta["attention_reason"] = ""
                    source = "brightway_proxy_family_direct_identity_fallback"
                else:
                    meta["runnable_conservative_candidate"] = True
                    meta["attention_reason"] = "proxy_family_context_sensitive_match"
                    source = "brightway_proxy_family_conservative_fallback"
            else:
                meta["runnable_conservative_candidate"] = True
                meta["attention_reason"] = "proxy_family_context_sensitive_match"
                source = "brightway_proxy_family_conservative_fallback"

            meta.update(self._non_direct_contract_metadata(contract))

            cand = Candidate(
                candidate_name=f"{name} | {ref} | Brightway",
                candidate_id=code,
                reference_product_name=ref or None,
                reference_unit=unit or None,
                location=loc or None,
                object_type=ctx.object_type,
                retrieval_score=float(score),
                semantic_score=None,
                provider_resolution_status="resolved",
                provider_id=code,
                source=source,
                metadata=meta,
            )
            out.append((score, cand))

        out.sort(key=lambda x: x[0], reverse=True)
        return out[:15]


    def retrieve(self, ctx: MappingRecordContext, strategy: StrategyResult) -> RetrievalResult:
        db = self._db()
        hints = dict(strategy.strategy_hints or {})
        require_market = bool(hints.get("require_market_dataset"))
        preferred = list(hints.get("preferred_candidate_patterns") or [])
        contract = self._build_contract(ctx, strategy)
        forbidden = self._sanitize_forbidden_identity_terms(
            [str(x).strip() for x in (hints.get("forbidden_candidate_patterns") or []) if str(x).strip()],
            required_terms=list(contract.required_identity_terms or []),
            positive_terms=[
                contract.target_reference_product or "",
                *preferred,
                *list(contract.primary_queries or []),
                *list(contract.auxiliary_queries or []),
                *[str(x).strip() for x in (hints.get("search_queries") or []) if str(x).strip()],
                *[str(x).strip() for x in (hints.get("fallback_queries") or []) if str(x).strip()],
            ],
        )

        ranked: list[tuple[float, Candidate]] = []
        ontology_pruned_count = 0
        ontology_pruned_reason_counts: dict[str, int] = {}
        ontology_pruned_examples: list[dict[str, Any]] = []

        for ds in db:
            name, ref, unit, loc, code = self._text(ds)

            keep, gate_reasons = self._semantic_hard_gate(
                family=contract.target_semantic_family,
                target_reference_product=contract.target_reference_product,
                require_market_dataset=require_market,
                name=name,
                ref=ref,
                unit=unit,
                preferred_patterns=preferred,
                required_identity_terms=contract.required_identity_terms,
                source_credit_identity_profile=contract.provider_family_contract.get("source_credit_identity_profile")
                if isinstance(contract.provider_family_contract, dict)
                else None,
            )
            if not keep:
                ontology_pruned_count += 1
                first_reason = "semantic_hard_gate:" + (gate_reasons[0] if gate_reasons else "rejected")
                ontology_pruned_reason_counts[first_reason] = ontology_pruned_reason_counts.get(first_reason, 0) + 1
                if len(ontology_pruned_examples) < 20:
                    ontology_pruned_examples.append({
                        "candidate_id": code,
                        "name": name,
                        "reference_product": ref,
                        "unit": unit,
                        "location": loc,
                        "reasons": gate_reasons[:8],
                        "audit_status": "semantic_hard_gate_rejected",
                    })
                continue

            identity_ok, identity_reasons = self._mapping_contract_identity_gate(contract, name, ref)
            if not identity_ok:
                ontology_pruned_count += 1
                first_reason = "mapping_contract_identity_gate:" + (identity_reasons[0] if identity_reasons else "rejected")
                ontology_pruned_reason_counts[first_reason] = ontology_pruned_reason_counts.get(first_reason, 0) + 1
                if len(ontology_pruned_examples) < 20:
                    ontology_pruned_examples.append({
                        "candidate_id": code,
                        "name": name,
                        "reference_product": ref,
                        "unit": unit,
                        "location": loc,
                        "reasons": identity_reasons[:8],
                        "audit_status": "mapping_contract_identity_gate_rejected",
                    })
                continue

            ontology_ok, ontology_reasons, ontology_audit = self._ontology_candidate_gate(
                contract=contract,
                ctx=ctx,
                name=name,
                ref=ref,
                unit=unit,
                loc=loc,
            )
            if not ontology_ok:
                ontology_pruned_count += 1
                first_reason = ontology_reasons[0] if ontology_reasons else "ontology_retrieval_gate:unknown"
                ontology_pruned_reason_counts[first_reason] = ontology_pruned_reason_counts.get(first_reason, 0) + 1
                if len(ontology_pruned_examples) < 20:
                    ontology_pruned_examples.append({
                        "candidate_id": code,
                        "name": name,
                        "reference_product": ref,
                        "unit": unit,
                        "location": loc,
                        "reasons": ontology_reasons[:8],
                        "audit_status": (ontology_audit.get("provider_family_compatibility") or {}).get("status") if isinstance(ontology_audit, dict) else None,
                    })
                continue

            score = 0.0
            reasons: list[str] = []
            reasons.extend(identity_reasons)
            reasons.extend(ontology_reasons)

            # N63: contract identity is the first-class ranking signal.
            # Lexical descriptors and geography come after identity.
            identity_priority_score, identity_priority_reasons = self._contract_first_identity_bonus(contract, name, ref)
            score += identity_priority_score
            reasons.extend(identity_priority_reasons)

            exact_target_score, exact_target_reasons = self._exact_target_channel(contract, name, ref)
            score += exact_target_score
            reasons.extend(exact_target_reasons)

            exact_anchor_score, exact_anchor_reasons = self._exact_anchor_channel(contract, name, ref)
            score += exact_anchor_score
            reasons.extend(exact_anchor_reasons)

            aggregate_score, aggregate_reasons = self._aggregate_proxy_priority_bonus(contract, name, ref)
            score += aggregate_score
            reasons.extend(aggregate_reasons)

            for q in contract.primary_queries:
                score += self._lexical_score(q, name, ref, exact_weight=100.0, token_weight=5.0)

            for q in contract.auxiliary_queries:
                score += self._lexical_score(q, name, ref, exact_weight=24.0, token_weight=2.0)

            text = self._norm(f"{name} || {ref}")

            for p in preferred:
                pp = self._norm(p)
                if pp and pp in text:
                    score += 12.0
                    reasons.append(f"preferred_pattern:{p}")

            for f in forbidden:
                ff = self._norm(f)
                forbidden_text = f" {self._norm(name)} || {self._norm(ref)} "
                forbidden_phrase = f" {ff} "
                if ff and forbidden_phrase in forbidden_text:
                    score -= 1000.0
                    reasons.append(f"forbidden_pattern:{f}")

            score += self._market_bonus(name, require_market)

            market_pref_score, market_pref_reasons = self._commodity_market_preference_bonus(contract, name, ref)
            score += market_pref_score
            reasons.extend(market_pref_reasons)

            hard_family_score, hard_family_reasons = self._family_specific_hard_bonus(
                contract.target_semantic_family, name, ref, unit
            )
            score += hard_family_score
            reasons.extend(hard_family_reasons)

            # Geography must be a tie-breaker after semantic identity/type/mode signals.
            pre_geography_score = score

            loc_score, loc_reasons, loc_audit = self._location_bonus(loc)
            score += loc_score
            reasons.extend(loc_reasons)

            fam_score, fam_reasons = self._family_specific_bonus(contract.target_semantic_family, name, ref, unit)
            score += fam_score
            reasons.extend(fam_reasons)

            cmp_score, cmp_reasons = self._compound_identity_bonus(contract, name, ref)
            score += cmp_score
            reasons.extend(cmp_reasons)

            pref_score, pref_reasons = self._semantic_prefilter_penalty(contract.target_semantic_family, name, ref, unit)
            score += pref_score
            reasons.extend(pref_reasons)

            if pre_geography_score <= 20.0 and contract.target_semantic_family in {
                "freight_transport_service",
                "generic_material_supply",
                "source_alignment_avoided_product_credit",
            }:
                continue

            if score <= 0:
                continue

            metadata = {
                "retrieval_channel": "legacy_behavior_retrieval",
                "strategy_name": strategy.strategy_name,
                "retrieval_contract": {
                    "primary_queries": list(contract.primary_queries),
                    "auxiliary_queries": list(contract.auxiliary_queries),
                    "target_reference_product": contract.target_reference_product,
                    "target_semantic_family": contract.target_semantic_family,
                    "primary_family": contract.primary_family,
                    "secondary_family": contract.secondary_family,
                    "route_type": contract.route_type,
                    "canonical_targets": list(contract.canonical_targets),
                    "retrieval_queries": list(contract.retrieval_queries),
                    "unit_dimensions": list(contract.unit_dimensions),
                    "direct_allowed": contract.direct_allowed,
                    "unknown_fallback": contract.unknown_fallback,
                    "aggregate_flow": contract.aggregate_flow,
                    "aggregate_proxy_policy": contract.aggregate_proxy_policy,
                    "exact_aggregate_provider_terms": list(contract.exact_aggregate_provider_terms),
                    "component_proxy_terms": list(contract.component_proxy_terms),
                    "central_proxy_strategy": contract.central_proxy_strategy,
                    "sensitivity_proxy_candidates": list(contract.sensitivity_proxy_candidates),
                    "required_identity_terms": list(contract.required_identity_terms),
                    "forbidden_identity_terms": list(contract.forbidden_identity_terms),
                    "provider_family_contract": dict(contract.provider_family_contract or {}),
                },
                "retrieval_reasons": reasons,
                "semantic_hard_gate_reasons": gate_reasons,
                "ontology_retrieval_gate_audit": ontology_audit,
                "pre_geography_score": float(pre_geography_score),
                "geography_audit": dict(loc_audit),
            }
            metadata.update(self._non_direct_contract_metadata(contract))
            metadata.update(self._aggregate_proxy_candidate_metadata(contract, name, ref))
            if any(str(reason).startswith("mapping_contract_functional_proxy_equivalence:") for reason in reasons):
                metadata.update({
                    "functional_proxy_candidate": True,
                    "runnable_proxy_candidate": True,
                    "needs_attention": True,
                    "risk_level": "medium",
                    "attention_reason": "functional_proxy_equivalence",
                    "manual_review_reason": "flow identity is represented by a canonical functional proxy",
                    "required_human_check": True,
                })

            cand = Candidate(
                candidate_name=f"{name} | {ref} | Brightway",
                candidate_id=code,
                reference_product_name=ref or None,
                reference_unit=unit or None,
                location=loc or None,
                object_type=ctx.object_type,
                retrieval_score=float(score),
                semantic_score=None,
                provider_resolution_status="resolved",
                provider_id=code,
                source="brightway_search",
                metadata=metadata,
            )
            ranked.append((score, cand))

        proxy_family_ranked = self._proxy_family_fallback_candidates(
            db,
            ctx,
            strategy,
            contract,
            require_market=require_market,
        )
        if proxy_family_ranked:
            existing_ids = {cand.candidate_id for _, cand in ranked}
            for fallback_score, fallback_cand in proxy_family_ranked:
                if fallback_cand.candidate_id not in existing_ids:
                    ranked.append((fallback_score, fallback_cand))
                    existing_ids.add(fallback_cand.candidate_id)

        ranked.sort(key=lambda x: x[0], reverse=True)
        top = [cand for _, cand in ranked[:15]]
        candidate_locations_seen = [display_location(c.location) for c in top if display_location(c.location)]
        selected_location = top[0].location if top else None
        geography_audit = self.geography_policy.summarize_selected(
            selected_location=selected_location,
            candidate_locations_seen=candidate_locations_seen,
        )

        return RetrievalResult(
            candidates=top,
            retrieval_metadata={
                "candidate_count": len(top),
                "retrieval_backend": "legacy_behavior_retrieval_v11_category_contract_profiles",
                "primary_queries": list(contract.primary_queries),
                "auxiliary_queries": list(contract.auxiliary_queries),
                "ontology_profile": {
                    "primary_family": contract.primary_family,
                    "secondary_family": contract.secondary_family,
                    "route_type": contract.route_type,
                    "canonical_targets": list(contract.canonical_targets),
                    "retrieval_queries": list(contract.retrieval_queries),
                    "unit_dimensions": list(contract.unit_dimensions),
                    "direct_allowed": contract.direct_allowed,
                    "unknown_fallback": contract.unknown_fallback,
                    "aggregate_flow": contract.aggregate_flow,
                    "aggregate_proxy_policy": contract.aggregate_proxy_policy,
                    "exact_aggregate_provider_terms": list(contract.exact_aggregate_provider_terms),
                    "component_proxy_terms": list(contract.component_proxy_terms),
                    "central_proxy_strategy": contract.central_proxy_strategy,
                    "sensitivity_proxy_candidates": list(contract.sensitivity_proxy_candidates),
                    "required_identity_terms": list(contract.required_identity_terms),
                    "forbidden_identity_terms": list(contract.forbidden_identity_terms),
                    "proxy_policy": contract.provider_family_contract.get("proxy_policy") if isinstance(contract.provider_family_contract, dict) else None,
                },
                "provider_family_contract": dict(contract.provider_family_contract or {}),
                "ontology_candidate_pruning": {
                    "pruned_count": ontology_pruned_count,
                    "reason_counts": ontology_pruned_reason_counts,
                    "examples": ontology_pruned_examples,
                    "policy": "secondary_family_route_unit_identity_gate_before_candidate_ranking",
                },
                "geography_policy": {
                    "requested_location": self.geography_policy.requested_location,
                    "location_fallback_order": list(self.geography_policy.fallback_locations),
                    "effective_location_order": self.geography_policy.effective_location_order,
                    "default_when_unspecified": "RoW_then_GLO",
                    "ranking_rule": "semantic_identity_dataset_type_mode_before_geography",
                },
                "geography_audit": geography_audit,
            },
        )

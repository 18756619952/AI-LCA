from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import re

import bw2data as bd

from src.mapping.category_policies import contains_any


@dataclass
class BW2Candidate:
    candidate_name: str
    candidate_id: str
    reference_product_name: str | None
    reference_unit: str | None
    location: str | None
    object_type: str | None
    retrieval_score: float
    semantic_score: float | None
    provider_resolution_status: str
    provider_id: str
    source: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_name": self.candidate_name,
            "candidate_id": self.candidate_id,
            "reference_product_name": self.reference_product_name,
            "reference_unit": self.reference_unit,
            "location": self.location,
            "object_type": self.object_type,
            "retrieval_score": self.retrieval_score,
            "semantic_score": self.semantic_score,
            "provider_resolution_status": self.provider_resolution_status,
            "provider_id": self.provider_id,
            "source": self.source,
            "metadata": self.metadata,
        }


class BW2CandidateSource:
    """
    Brightway-native candidate retrieval layer.

    Phase 1.2 change:
    retrieval is now strategy-controlled:
    - target_reference_product is the primary query when available
    - preferred patterns become active auxiliary retrieval anchors
    - raw/canonical flow name becomes secondary fallback, not the default driver
    """

    def __init__(self, project_name: str, database_name: str):
        self.project_name = project_name
        self.database_name = database_name

    _DATASET_CACHE: dict[tuple[str, str], list[dict[str, str]]] = {}
    _WEAK_QUERY_TOKENS = {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "market",
        "of",
        "production",
        "the",
        "to",
        "virgin",
        "with",
    }

    def _db(self):
        bd.projects.set_current(self.project_name)
        if self.database_name not in bd.databases:
            raise RuntimeError(
                f"Brightway database '{self.database_name}' not found in project '{self.project_name}'. "
                f"Available: {list(bd.databases)}"
            )
        return bd.Database(self.database_name)

    def _dataset_records(self) -> list[dict[str, str]]:
        cache_key = (self.project_name, self.database_name)
        cached = self._DATASET_CACHE.get(cache_key)
        if cached is not None:
            return cached

        records: list[dict[str, str]] = []
        for ds in self._db():
            try:
                code = str(ds.key[1])
            except Exception:
                code = str(ds.get("code") or "")
            records.append(
                {
                    "name": str(ds.get("name") or ""),
                    "reference_product": str(ds.get("reference product") or ds.get("reference_product") or ""),
                    "location": str(ds.get("location") or ""),
                    "unit": str(ds.get("unit") or ""),
                    "code": code,
                }
            )
        self._DATASET_CACHE[cache_key] = records
        return records

    @staticmethod
    def _norm(text: str | None) -> str:
        return re.sub(r"\s+", " ", str(text or "").strip().lower())

    @staticmethod
    def _tokenize(text: str | None) -> list[str]:
        return [t for t in re.split(r"[^a-zA-Z0-9]+", BW2CandidateSource._norm(text)) if t]

    def _market_bonus(self, ds_name: str, require_market_dataset: bool) -> float:
        ds_name_l = self._norm(ds_name)
        is_market = ("market for" in ds_name_l) or ("market group for" in ds_name_l)
        if require_market_dataset and is_market:
            return 30.0
        if require_market_dataset and not is_market:
            return -20.0
        if is_market:
            return 8.0
        return 0.0

    def _geography_bonus(self, location: str | None) -> float:
        loc = self._norm(location)
        if loc in {"glo", "global"}:
            return 12.0
        if loc in {"row", "rest-of-world", "rest of world", "rest-of world"}:
            return 10.0
        return 0.0

    def _source_location_bonus(self, location: str | None, hints: dict[str, Any]) -> float:
        required = self._norm(hints.get("source_required_location"))
        loc = self._norm(location)
        if required and loc == required:
            return 1000.0
        fallbacks = [self._norm(x) for x in (hints.get("source_location_fallbacks") or []) if self._norm(x)]
        if loc and loc in fallbacks:
            return 80.0
        return 0.0

    def _target_location_bonus(self, ds_name: str, location: str | None, hints: dict[str, Any]) -> float:
        target = str(hints.get("target_location") or "").strip().upper()
        loc = str(location or "").strip().upper()
        if not target or not loc:
            return 0.0
        ds_name_l = self._norm(ds_name)
        if loc == target:
            return 520.0
        if self._activity_mentions_target_region(ds_name_l, target):
            return 460.0
        if "import from" in ds_name_l:
            return -120.0
        if loc in self._regional_locations_for_target(target):
            return 340.0
        fallbacks = [
            str(x or "").strip().upper()
            for x in (hints.get("location_fallbacks") or [])
            if str(x or "").strip()
        ]
        if loc in fallbacks:
            base = 80.0
            if loc in {"GLO", "ROW"}:
                base = 25.0
            elif loc in self._regional_market_locations():
                base = 220.0
            return base
        if loc in {"GLO", "ROW"}:
            return 20.0
        return 0.0

    def _should_apply_target_location_bonus(self, object_type: str, context_role: Any) -> bool:
        object_l = self._norm(object_type)
        role_l = self._norm(context_role)
        return (
            "electricity" in object_l
            or role_l in {"electricity_market_supply", "market_utility_supply"}
        )

    @staticmethod
    def _regional_market_locations() -> set[str]:
        return {
            "RER",
            "RNA",
            "RLA",
            "RAF",
            "RAS",
            "RME",
            "ENTSO-E",
            "EUROPE",
            "EUROPE WITHOUT SWITZERLAND",
            "NORTH AMERICA",
        }

    @classmethod
    def _regional_locations_for_target(cls, target: str) -> set[str]:
        if target in {"PL", "DE", "FR", "ES", "IT", "NL", "BE", "AT", "CZ", "DK", "SE", "NO", "FI", "EU"}:
            return {"RER", "ENTSO-E", "EUROPE", "EUROPE WITHOUT SWITZERLAND"}
        if target in {"US", "CA", "MX"}:
            return {"RNA", "NORTH AMERICA"}
        return set()

    @staticmethod
    def _activity_mentions_target_region(activity: str, target: str) -> bool:
        if not activity or not target:
            return False
        aliases = {
            "US": (" us-", "us-", "usa", "united states"),
            "CA": (" ca-", "ca-", "canada"),
            "PL": (" pl", "pl-", "poland"),
            "CN": (" cn", "cn-", "china"),
        }
        target_l = target.lower()
        return target_l in activity or any(alias in activity for alias in aliases.get(target, ()))

    def _source_preferred_provider_bonus(self, ds_name: str, ds_ref: str, location: str | None, hints: dict[str, Any]) -> float:
        rule = hints.get("source_preferred_provider_rule")
        if not isinstance(rule, dict):
            return 0.0
        score = 0.0
        name_l = self._norm(ds_name)
        ref_l = self._norm(ds_ref)
        loc_l = self._norm(location)
        activity_contains = self._norm(rule.get("activity_name_contains"))
        reference_product = self._norm(rule.get("reference_product"))
        required_location = self._norm(rule.get("location"))
        if activity_contains and activity_contains in name_l:
            score += 220.0
        if reference_product and reference_product == ref_l:
            score += 160.0
        elif reference_product and reference_product in ref_l:
            score += 80.0
        if required_location and loc_l == required_location:
            score += 260.0
        return score

    def _preferred_pattern_bonus(self, ds_name: str, ds_ref: str, preferred: list[str]) -> float:
        text = f"{self._norm(ds_name)} || {self._norm(ds_ref)}"
        score = 0.0
        for p in preferred:
            p_l = self._norm(p)
            if p_l and p_l in text:
                score += 12.0
        return score

    def _forbidden_pattern_penalty(self, ds_name: str, ds_ref: str, forbidden: list[str]) -> float:
        text = f"{self._norm(ds_name)} || {self._norm(ds_ref)}"
        for p in forbidden:
            p_l = self._norm(p)
            if p_l and self._contains_phrase(text, p_l):
                return -1000.0
        return 0.0

    @staticmethod
    def _contains_phrase(text: str, phrase: str) -> bool:
        if not phrase:
            return False
        if re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text):
            return True
        return False

    def _waste_treatment_service_score(
        self,
        *,
        raw_flow_name: str,
        canonical_flow_name: str,
        ds_name: str,
        ds_ref: str,
        ds_unit: str,
        retrieval_contract: dict[str, Any],
        strategy_hints: dict[str, Any],
    ) -> float:
        target_text = self._norm(
            " ".join(
                [
                    raw_flow_name,
                    canonical_flow_name,
                    str(strategy_hints.get("target_reference_product") or ""),
                    str(strategy_hints.get("target_semantic_family") or ""),
                    " ".join(str(x) for x in retrieval_contract.get("primary_queries") or []),
                ]
            )
        )
        if not any(term in target_text for term in ("waste", "landfill", "incinerat", "waste-to-energy", "waste to energy")):
            return 0.0

        candidate_text = self._norm(f"{ds_name} {ds_ref}")
        ref_text = self._norm(ds_ref)
        unit_text = self._norm(ds_unit)
        score = 0.0

        target_incineration = any(
            term in target_text
            for term in ("waste-to-energy", "waste to energy", "incineration", "incinerat", "waste incineration")
        )
        target_landfill = ("landfill" in target_text) and not target_incineration

        if target_incineration:
            if "incinerat" in candidate_text:
                score += 220.0
            if "treatment of municipal solid waste, incineration" in self._norm(ds_name):
                score += 180.0
            if "municipal solid waste" in ref_text and "incinerat" in self._norm(ds_name):
                score += 80.0
            if "landfill" in candidate_text:
                score -= 500.0
            if contains_any(ref_text, ["electricity", "heat"]) or unit_text in {"kilowatt hour", "megajoule"}:
                score -= 180.0
        elif target_landfill:
            if "landfill" in candidate_text:
                score += 120.0
            if "incinerat" in candidate_text:
                score -= 260.0

        return score

    def _electricity_generation_route_score(self, ds_name: str, ds_ref: str, ds_unit: str, hints: dict[str, Any]) -> float:
        provider_contract = hints.get("provider_family_contract") if isinstance(hints.get("provider_family_contract"), dict) else {}
        route = self._norm(hints.get("electricity_generation_route") or provider_contract.get("electricity_generation_route"))
        if not route:
            return 0.0
        text = self._norm(f"{ds_name} {ds_ref}")
        ref = self._norm(ds_ref)
        unit = self._norm(ds_unit).replace("kilowatt-hour", "kilowatt hour")
        is_electricity_supply = ref.startswith("electricity") and unit in {"kilowatt hour", "kwh"}
        route_terms = [route]
        if route == "geothermal":
            route_terms.append("deep geothermal")
        if route == "photovoltaic":
            route_terms.extend(["photovoltaic", "solar"])
        if route == "hydro":
            route_terms.extend(["hydro", "hydropower"])
        if any(term and term in text for term in dict.fromkeys(route_terms)) and is_electricity_supply:
            return 900.0
        if any(term and term in text for term in dict.fromkeys(route_terms)) and not is_electricity_supply:
            return -420.0
        if "electricity" in text:
            return -260.0
        return 0.0

    def _lexical_score(
        self,
        *,
        query_name: str,
        ds_name: str,
        ds_ref: str,
        exact_weight: float = 100.0,
        prefix_weight: float = 45.0,
        contains_weight: float = 22.0,
        token_weight: float = 4.0,
    ) -> float:
        q = self._norm(query_name)
        n = self._norm(ds_name)
        r = self._norm(ds_ref)
        score = 0.0

        if not q:
            return 0.0

        if q == n:
            score += exact_weight
        if q == r:
            score += exact_weight * 0.95
        if n.startswith(q):
            score += prefix_weight
        if r.startswith(q):
            score += prefix_weight * 0.9
        if q in n:
            score += contains_weight
        if q in r:
            score += contains_weight * 0.9

        q_tokens = {
            token
            for token in self._tokenize(q)
            if token not in self._WEAK_QUERY_TOKENS
        }
        nr_tokens = set(self._tokenize(f"{n} {r}"))
        overlap = len(q_tokens & nr_tokens)
        if overlap:
            minimum_overlap = 2 if len(q_tokens) >= 2 and score <= 0 else 1
            if overlap >= minimum_overlap:
                score += overlap * token_weight
        return score

    def _reference_product_bonus(
        self,
        *,
        target_reference_product: str | None,
        ds_ref: str,
    ) -> float:
        target = self._norm(target_reference_product)
        ref = self._norm(ds_ref)
        if not target:
            return 0.0
        if target == ref:
            return 90.0
        if target and target in ref:
            return 28.0
        return 0.0

    def _build_retrieval_contract(
        self,
        *,
        raw_flow_name: str,
        canonical_flow_name: str,
        strategy_name: str,
        strategy_hints: dict[str, Any] | None,
    ) -> dict[str, Any]:
        hints = dict(strategy_hints or {})
        target_reference_product = str(hints.get("target_reference_product") or "").strip()
        preferred_patterns = [str(x).strip() for x in (hints.get("preferred_candidate_patterns") or []) if str(x).strip()]
        target_semantic_family = str(hints.get("target_semantic_family") or "").strip()

        primary_queries: list[str] = []
        auxiliary_queries: list[str] = []

        # strategy-controlled primary query selection
        if target_reference_product:
            primary_queries.append(target_reference_product)

        # promote strong preferred patterns, but avoid noisy duplicates
        for p in preferred_patterns:
            if p.lower() == target_reference_product.lower():
                continue
            auxiliary_queries.append(p)

        # raw/canonical names are fallback signals, not primary when strategy already knows target
        if canonical_flow_name and canonical_flow_name.lower() != target_reference_product.lower():
            auxiliary_queries.append(canonical_flow_name)
        if raw_flow_name and raw_flow_name.lower() not in {q.lower() for q in primary_queries + auxiliary_queries}:
            auxiliary_queries.append(raw_flow_name)

        # family-aware auxiliary anchors
        if target_semantic_family == "inorganic_fertilizer_supply" and target_reference_product:
            auxiliary_queries.append("inorganic fertiliser")
            auxiliary_queries.append("fertiliser")
        elif target_semantic_family == "freight_transport_service":
            auxiliary_queries.append("transport, freight, lorry")
        elif target_semantic_family == "market_utility_supply":
            auxiliary_queries.append("market supply")

        # dedupe preserve order
        def dedupe(items: list[str]) -> list[str]:
            seen = set()
            out: list[str] = []
            for item in items:
                key = item.lower().strip()
                if not key or key in seen:
                    continue
                seen.add(key)
                out.append(item)
            return out

        primary_queries = dedupe(primary_queries)
        auxiliary_queries = dedupe(auxiliary_queries)

        return {
            "primary_queries": primary_queries,
            "auxiliary_queries": auxiliary_queries,
            "target_reference_product": target_reference_product or None,
            "target_semantic_family": target_semantic_family or None,
        }

    def _strategy_query_score(
        self,
        *,
        ds_name: str,
        ds_ref: str,
        retrieval_contract: dict[str, Any],
    ) -> float:
        score = 0.0
        primary_queries = list(retrieval_contract.get("primary_queries") or [])
        auxiliary_queries = list(retrieval_contract.get("auxiliary_queries") or [])

        for q in primary_queries:
            score += self._lexical_score(
                query_name=q,
                ds_name=ds_name,
                ds_ref=ds_ref,
                exact_weight=120.0,
                prefix_weight=54.0,
                contains_weight=28.0,
                token_weight=5.0,
            )

        for q in auxiliary_queries:
            score += self._lexical_score(
                query_name=q,
                ds_name=ds_name,
                ds_ref=ds_ref,
                exact_weight=36.0,
                prefix_weight=18.0,
                contains_weight=10.0,
                token_weight=2.0,
            )

        return score

    def search_candidates(
        self,
        *,
        raw_flow_name: str,
        canonical_flow_name: str,
        object_type: str,
        strategy_name: str,
        strategy_hints: dict[str, Any] | None = None,
        top_k: int = 15,
    ) -> list[BW2Candidate]:
        hints = dict(strategy_hints or {})
        preferred = list(hints.get("preferred_candidate_patterns") or [])
        forbidden = list(hints.get("forbidden_candidate_patterns") or [])
        require_market_dataset = bool(hints.get("require_market_dataset"))
        route_specific_electricity = bool(
            hints.get("electricity_generation_route")
            or (
                isinstance(hints.get("provider_family_contract"), dict)
                and hints["provider_family_contract"].get("electricity_generation_route")
            )
        )
        context_prior = dict(hints.get("context_prior") or {})
        likely_state = context_prior.get("likely_state")
        context_role = context_prior.get("functional_role")

        retrieval_contract = self._build_retrieval_contract(
            raw_flow_name=raw_flow_name,
            canonical_flow_name=canonical_flow_name,
            strategy_name=strategy_name,
            strategy_hints=hints,
        )

        candidates: list[BW2Candidate] = []
        for ds in self._dataset_records():
            ds_name = ds["name"]
            ds_ref = ds["reference_product"]
            ds_loc = ds["location"]
            ds_unit = ds["unit"]
            ds_code = ds["code"]

            forbidden_penalty = self._forbidden_pattern_penalty(ds_name, ds_ref, forbidden)
            if forbidden_penalty <= -999.0:
                continue

            query_score = self._strategy_query_score(
                ds_name=ds_name,
                ds_ref=ds_ref,
                retrieval_contract=retrieval_contract,
            )
            reference_score = self._reference_product_bonus(
                target_reference_product=hints.get("target_reference_product"),
                ds_ref=ds_ref,
            )
            source_preferred_score = self._source_preferred_provider_bonus(ds_name, ds_ref, ds_loc, hints)
            preferred_score = self._preferred_pattern_bonus(ds_name, ds_ref, preferred)
            waste_service_score = self._waste_treatment_service_score(
                raw_flow_name=raw_flow_name,
                canonical_flow_name=canonical_flow_name,
                ds_name=ds_name,
                ds_ref=ds_ref,
                ds_unit=ds_unit,
                retrieval_contract=retrieval_contract,
                strategy_hints=hints,
            )
            electricity_route_score = self._electricity_generation_route_score(ds_name, ds_ref, ds_unit, hints)
            relevance_score = (
                query_score
                + reference_score
                + source_preferred_score
                + preferred_score
                + waste_service_score
                + electricity_route_score
            )
            if relevance_score <= 0:
                continue

            score = relevance_score
            score += self._market_bonus(ds_name, require_market_dataset=require_market_dataset)
            score += self._source_location_bonus(ds_loc, hints)
            if self._should_apply_target_location_bonus(object_type, context_role) and not route_specific_electricity:
                score += self._target_location_bonus(ds_name, ds_loc, hints)
            score += self._geography_bonus(ds_loc)
            score += forbidden_penalty

            ds_text = self._norm(f"{ds_name} {ds_ref}")
            if likely_state and self._norm(likely_state) in ds_text:
                score += 8.0
            # Generic role-aware boost: contextual priors may describe broad
            # market-supply families, but not one specific test-flow branch.
            if context_role and str(context_role).endswith("_market_supply"):
                role_family = str(context_role).replace("_market_supply", "").replace("_", " ")
                if contains_any(ds_text, role_family.split()):
                    score += 5.0
            if context_role == "freight_transport_service" and "transport" in ds_text:
                score += 5.0
            if context_role in {"industrial_biocatalyst_input", "fermentation_biological_input", "biological_process_input"}:
                if contains_any(ds_text, ["enzyme", "biocatalyst", "microorganism", "fermentation", "biomass"]):
                    score += 5.0

            if score <= 0:
                continue

            candidates.append(
                BW2Candidate(
                    candidate_name=f"{ds_name} | {ds_ref} | Brightway",
                    candidate_id=ds_code,
                    reference_product_name=ds_ref or None,
                    reference_unit=ds_unit or None,
                    location=ds_loc or None,
                    object_type=object_type,
                    retrieval_score=float(score),
                    semantic_score=None,
                    provider_resolution_status="resolved",
                    provider_id=ds_code,
                    source="brightway_search",
                    metadata={
                        "retrieval_channel": "bw2_native_candidate_source",
                        "strategy_name": strategy_name,
                        "context_role": context_role,
                        "likely_state": likely_state,
                        "retrieval_contract": retrieval_contract,
                    },
                )
            )

        candidates.sort(
            key=lambda x: (
                -x.retrieval_score,
                self._norm(x.candidate_name),
                self._norm(x.location),
                x.candidate_id,
            )
        )
        return candidates[:top_k]

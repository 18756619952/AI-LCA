from __future__ import annotations

import json
import os
import re
from typing import Any

from src.llm.openai_compatible_client import (
    call_openai_compatible_chat,
    detect_openai_compatible_config,
)


def _norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def _safe_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for x in value:
        s = str(x or "").strip()
        if s:
            out.append(s)
    return out


def _safe_str(value: Any) -> str | None:
    s = str(value or "").strip()
    return s or None


def _merge_unique(base: list[str], extra: list[str]) -> list[str]:
    seen = set()
    out: list[str] = []
    for item in list(base) + list(extra):
        s = str(item or "").strip()
        if not s:
            continue
        k = s.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(s)
    return out


class BW2LLMFrontend:
    """
    LLM-assisted semantic frontend for retrieval strategy hints.

    This class now uses the shared OpenAI-compatible client:
        src.llm.openai_compatible_client

    Output schema remains compatible with previous versions.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int | None = None,
        max_retries: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        self.enabled = enabled
        self.model_override = model
        self.api_key_override = api_key
        self.base_url_override = base_url
        env_timeout = os.getenv("LLM_MAPPING_FRONTEND_TIMEOUT_SECONDS")
        self.timeout_override = timeout
        if self.timeout_override is None and env_timeout not in (None, ""):
            self.timeout_override = int(float(env_timeout))
        if self.timeout_override is None:
            self.timeout_override = 20
        self.max_retries = int(max_retries or 1)
        self.temperature_override = temperature
        self.max_tokens_override = max_tokens

    def _config(self):
        config = detect_openai_compatible_config()

        if self.model_override:
            config.model = self.model_override
        if self.api_key_override:
            config.api_key = self.api_key_override
        if self.base_url_override:
            config.base_url = self.base_url_override.rstrip("/")
        if self.timeout_override is not None:
            config.timeout_seconds = float(self.timeout_override)
        if self.temperature_override is not None:
            config.temperature = float(self.temperature_override)
        else:
            # Preserve previous frontend behavior: slightly more exploratory than reviewer.
            config.temperature = 0.1

        if self.max_tokens_override is not None:
            config.max_tokens = int(self.max_tokens_override)
        else:
            config.max_tokens = min(int(config.max_tokens or 900), 900)

        missing = []
        if not config.api_key:
            missing.append("api_key")
        if not config.base_url:
            missing.append("base_url")
        if not config.model:
            missing.append("model")
        config.missing = missing
        config.usable = not missing

        return config

    def is_available(self) -> bool:
        config = self._config()
        return bool(self.enabled and config.usable)

    def infer_frontend(
        self,
        *,
        record: dict[str, Any],
        context_pack: dict[str, Any],
        semantic_profile: dict[str, Any],
        heuristic_prior: dict[str, Any],
        strategy_name: str,
        strategy_hints: dict[str, Any],
    ) -> dict[str, Any]:
        fallback = {
            "frontend_backend": "disabled_or_unconfigured",
            "used_llm": False,
            "functional_role": None,
            "likely_state": None,
            "target_reference_product": None,
            "preferred_candidate_patterns": [],
            "forbidden_candidate_patterns": [],
            "search_queries": [],
            "fallback_queries": [],
            "required_identity_terms": [],
            "forbidden_identity_terms": [],
            "proxy_family": None,
            "proxy_search_terms": [],
            "equivalence_basis": None,
            "require_market_dataset": None,
            "proxy_allowed": None,
            "confidence": "none",
            "rationale": "LLM frontend unavailable; fallback to heuristic frontend only.",
        }

        if not self.is_available():
            return fallback

        prompt = self._build_prompt(
            record=record,
            context_pack=context_pack,
            semantic_profile=semantic_profile,
            heuristic_prior=heuristic_prior,
            strategy_name=strategy_name,
            strategy_hints=strategy_hints,
        )

        try:
            result = call_openai_compatible_chat(
                config=self._config(),
                response_format_json=True,
                timeout=self.timeout_override,
                messages=[
                    {"role": "system", "content": "You must output valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
            )

            if not result.get("ok"):
                raise RuntimeError(result.get("error") or "Unknown shared LLM client failure")

            parsed = result.get("json")
            if not isinstance(parsed, dict):
                parsed = self._parse_response(result.get("content") or "")

            return {
                "frontend_backend": "openai_compatible_chat",
                "used_llm": True,
                "llm_client": "src.llm.openai_compatible_client",
                "llm_provider": (result.get("config") or {}).get("provider"),
                "llm_model": (result.get("config") or {}).get("model"),
                "functional_role": _safe_str(parsed.get("functional_role")),
                "likely_state": _safe_str(parsed.get("likely_state")),
                "target_reference_product": _safe_str(parsed.get("target_reference_product")),
                "preferred_candidate_patterns": _safe_list(parsed.get("preferred_candidate_patterns")),
                "forbidden_candidate_patterns": _safe_list(parsed.get("forbidden_candidate_patterns")),
                "search_queries": _safe_list(parsed.get("search_queries")),
                "fallback_queries": _safe_list(parsed.get("fallback_queries")),
                "required_identity_terms": _safe_list(parsed.get("required_identity_terms")),
                "forbidden_identity_terms": _safe_list(parsed.get("forbidden_identity_terms")),
                "proxy_family": _safe_str(parsed.get("proxy_family")),
                "proxy_search_terms": _safe_list(parsed.get("proxy_search_terms")),
                "equivalence_basis": _safe_str(parsed.get("equivalence_basis")),
                "require_market_dataset": parsed.get("require_market_dataset"),
                "proxy_allowed": parsed.get("proxy_allowed"),
                "confidence": _safe_str(parsed.get("confidence")) or "low",
                "rationale": _safe_str(parsed.get("rationale")) or "",
            }

        except Exception as e:
            return {
                "frontend_backend": "openai_compatible_chat_failed",
                "used_llm": False,
                "llm_client": "src.llm.openai_compatible_client",
                "functional_role": None,
                "likely_state": None,
                "target_reference_product": None,
                "preferred_candidate_patterns": [],
                "forbidden_candidate_patterns": [],
                "search_queries": [],
                "fallback_queries": [],
                "required_identity_terms": [],
                "forbidden_identity_terms": [],
                "proxy_family": None,
                "proxy_search_terms": [],
                "equivalence_basis": None,
                "require_market_dataset": None,
                "proxy_allowed": None,
                "confidence": "none",
                "rationale": (
                    "LLM frontend failed and fell back to heuristic-only mode: "
                    f"{type(e).__name__}: {e}"
                ),
            }

    def apply_frontend_to_strategy_hints(
        self,
        *,
        strategy_hints: dict[str, Any],
        llm_frontend_result: dict[str, Any],
    ) -> dict[str, Any]:
        hints = dict(strategy_hints or {})
        llm = dict(llm_frontend_result or {})

        hints["preferred_candidate_patterns"] = _merge_unique(
            list(hints.get("preferred_candidate_patterns") or []),
            list(llm.get("preferred_candidate_patterns") or []),
        )
        hints["forbidden_candidate_patterns"] = _merge_unique(
            list(hints.get("forbidden_candidate_patterns") or []),
            list(llm.get("forbidden_candidate_patterns") or []),
        )

        # LLM mapping contract fields. These are not final dataset choices;
        # downstream retrieval and closure must enforce them as constraints.
        hints["search_queries"] = _merge_unique(
            list(hints.get("search_queries") or []),
            list(llm.get("search_queries") or []),
        )
        hints["fallback_queries"] = _merge_unique(
            list(hints.get("fallback_queries") or []),
            list(llm.get("fallback_queries") or []),
        )
        hints["required_identity_terms"] = _merge_unique(
            list(hints.get("required_identity_terms") or []),
            list(llm.get("required_identity_terms") or []),
        )
        hints["forbidden_identity_terms"] = _merge_unique(
            list(hints.get("forbidden_identity_terms") or []),
            list(llm.get("forbidden_identity_terms") or []),
        )
        hints["proxy_search_terms"] = _merge_unique(
            list(hints.get("proxy_search_terms") or []),
            list(llm.get("proxy_search_terms") or []),
        )
        if llm.get("proxy_family"):
            hints["proxy_family"] = llm["proxy_family"]
        if llm.get("equivalence_basis"):
            hints["equivalence_basis"] = llm["equivalence_basis"]

        if llm.get("target_reference_product"):
            hints["target_reference_product"] = llm["target_reference_product"]

        if isinstance(llm.get("require_market_dataset"), bool) and not hints.get("allow_generation_dataset"):
            hints["require_market_dataset"] = llm["require_market_dataset"]

        if isinstance(llm.get("proxy_allowed"), bool):
            hints["proxy_allowed"] = llm["proxy_allowed"]

        if llm.get("functional_role"):
            hints["llm_functional_role"] = llm["functional_role"]

        if llm.get("likely_state"):
            hints["llm_likely_state"] = llm["likely_state"]

        hints["llm_frontend_result"] = llm
        return hints

    def _build_prompt(
        self,
        *,
        record: dict[str, Any],
        context_pack: dict[str, Any],
        semantic_profile: dict[str, Any],
        heuristic_prior: dict[str, Any],
        strategy_name: str,
        strategy_hints: dict[str, Any],
    ) -> str:
        return f"""
You are helping map LCI flows to ecoinvent/Brightway datasets.

Your task is NOT to choose the final dataset.
Your task is to infer the flow's semantic role BEFORE retrieval.

Return STRICT JSON only with keys:
functional_role, likely_state, target_reference_product,
preferred_candidate_patterns, forbidden_candidate_patterns, search_queries, fallback_queries,
required_identity_terms, forbidden_identity_terms, proxy_family, proxy_search_terms, equivalence_basis,
require_market_dataset, proxy_allowed, confidence, rationale

Rules:
- Be conservative.
- Prefer generic commodity/market semantics over process-specific transformation datasets unless context clearly requires otherwise.
- If the flow is a utility/carrier/service, infer supply semantics, not internal production semantics.
- For transport services, avoid refrigerated/cold-chain unless context explicitly says so.
- For electricity, prefer ordinary grid market/group semantics unless context explicitly says waste incineration or specific generation route.
- For natural gas in process heat/upgrading contexts, avoid vehicle-grade unless context explicitly says transport fuel.
- For herbicide(active ingredient), prefer market/product semantics around the active ingredient.
- For biological process aids, enzymes, microbial cultures, or other bio-process inputs, if direct match is doubtful, you may allow a traceable proxy family.
- For commodity chemicals, minerals, pH regulators, fertilizers, fuels, electricity, and transport services, generate a mapping contract: required_identity_terms, forbidden_identity_terms, search_queries, fallback_queries, proxy_allowed, and equivalence_basis.
- required_identity_terms are hard identity anchors. Example: sodium hydroxide -> ["sodium", "hydroxide"]; calcium carbonate -> ["calcium", "carbonate"]; calcium oxide -> ["calcium", "oxide"].
- forbidden_identity_terms are hard exclusions. Example for ordinary bulk chemicals/minerals: ["NMC", "NMC811", "battery", "cathode", "lithium", "precursor"].
- If the flow is a named chemical or material and no close identity-preserving proxy is justified, set proxy_allowed=false.
- Do not use broad suffixes such as oxide/hydroxide/carbonate alone as sufficient proxy identity.
- If proxy_allowed=true, specify proxy_family, proxy_search_terms, and equivalence_basis; otherwise keep proxy_family null and proxy_search_terms empty.

Record:
{json.dumps(record, ensure_ascii=False, indent=2)}

Context pack:
{json.dumps(context_pack, ensure_ascii=False, indent=2)}

Semantic profile:
{json.dumps(semantic_profile, ensure_ascii=False, indent=2)}

Heuristic prior:
{json.dumps(heuristic_prior, ensure_ascii=False, indent=2)}

Strategy:
{json.dumps({"strategy_name": strategy_name, "strategy_hints": strategy_hints}, ensure_ascii=False, indent=2)}
""".strip()

    def _parse_response(self, raw: str) -> dict[str, Any]:
        raw = raw.strip()
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not m:
                return {}
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, dict) else {}

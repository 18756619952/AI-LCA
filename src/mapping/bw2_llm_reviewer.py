from __future__ import annotations

import json
import re
from typing import Any

from src.mapping.category_policies import contains_any, looks_like_bulk_mineral_or_ph_regulator

from src.llm.openai_compatible_client import (
    call_openai_compatible_chat,
    detect_openai_compatible_config,
)


_ALLOWED_DECISIONS = {"accept", "reject", "escalate"}
_ALLOWED_MATCH_TYPES = {"direct", "proxy", "invalid", "uncertain"}
_ALLOWED_CONFIDENCE = {"high", "medium", "low", "none"}


def _norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _safe_str(value: Any) -> str | None:
    s = str(value or "").strip()
    return s or None


def _coerce_decision(value: Any, fallback: str = "escalate") -> str:
    v = _norm(str(value or ""))
    return v if v in _ALLOWED_DECISIONS else fallback


def _coerce_match_type(value: Any, fallback: str = "uncertain") -> str:
    v = _norm(str(value or ""))
    return v if v in _ALLOWED_MATCH_TYPES else fallback


def _coerce_confidence(value: Any, fallback: str = "low") -> str:
    v = _norm(str(value or ""))
    return v if v in _ALLOWED_CONFIDENCE else fallback


def _safe_bool(value: Any, fallback: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    return fallback



def _candidate_text(candidate: dict[str, Any] | None) -> str:
    if not isinstance(candidate, dict):
        return ""
    return _norm(" || ".join(str(candidate.get(k) or "") for k in [
        "candidate_name", "name", "reference_product_name", "reference product", "unit"
    ]))


def _record_flow_name(record: dict[str, Any]) -> str:
    return _norm(
        record.get("flow_name")
        or record.get("raw_flow_name")
        or record.get("canonical_flow_name")
        or ""
    )


def _context_sensitive_reviewer_downgrade(
    *,
    record: dict[str, Any],
    selected_candidate: dict[str, Any] | None,
    reviewer_result: dict[str, Any],
) -> dict[str, Any]:
    flow = _record_flow_name(record)
    cand = _candidate_text(selected_candidate)
    specialty_terms = ["precipitated", "purified", "pharmaceutical", "laboratory", "reagent", "high purity", "specialty"]
    bulk_candidate_terms = ["soil ph raising agent", "limestone", "liming agent", "mineral amendment"]

    if (
        looks_like_bulk_mineral_or_ph_regulator(flow)
        and contains_any(cand, specialty_terms)
        and not contains_any(cand, bulk_candidate_terms)
    ):
        out = dict(reviewer_result)
        out["decision"] = "accept"
        out["match_type"] = "direct"
        out["confidence"] = "medium"
        out["required_human_check"] = True
        out["runnable_conservative_accept"] = True
        out["risk_level"] = "high"
        out["attention_reason"] = "context_sensitive_material_match"
        warnings = out.get("semantic_warnings") if isinstance(out.get("semantic_warnings"), list) else []
        warnings.append("context_sensitive_bulk_mineral_vs_specialty_chemical_candidate")
        out["semantic_warnings"] = warnings
        rationale = out.get("rationale") or ""
        out["rationale"] = (rationale + " Context-sensitive bulk mineral/specialty chemical match included as runnable conservative mapping pending manual review.").strip()
        return out
    return reviewer_result

class BW2LLMReviewer:
    """
    Structured reviewer for candidate mapping closure.

    This class now uses the shared OpenAI-compatible client:
        src.llm.openai_compatible_client

    The output schema is intentionally kept compatible with earlier versions:
        reviewer_backend
        used_llm
        decision
        match_type
        confidence
        rationale
        required_human_check
        proxy_note
        unit_warning
        semantic_warnings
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
        self.timeout_override = timeout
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
        if self.max_tokens_override is not None:
            config.max_tokens = int(self.max_tokens_override)
        else:
            # Keep reviewer responses compact and compatible with the previous default.
            config.max_tokens = min(int(config.max_tokens or 1200), 1200)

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

    def review(
        self,
        *,
        record: dict[str, Any],
        context_pack: dict[str, Any] | None,
        semantic_profile: dict[str, Any] | None,
        strategy_name: str,
        strategy_hints: dict[str, Any],
        selected_candidate: dict[str, Any] | None,
        rule_decision: str,
        rule_score: float | None,
        rule_reasons: list[str],
        top_candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        fallback = self._offline_review(
            record=record,
            strategy_name=strategy_name,
            strategy_hints=strategy_hints,
            selected_candidate=selected_candidate,
            rule_decision=rule_decision,
            rule_score=rule_score,
            rule_reasons=rule_reasons,
        )

        if not self.is_available() or selected_candidate is None:
            return fallback

        prompt = self._build_prompt(
            record=record,
            context_pack=context_pack or {},
            semantic_profile=semantic_profile or {},
            strategy_name=strategy_name,
            strategy_hints=strategy_hints,
            selected_candidate=selected_candidate,
            rule_decision=rule_decision,
            rule_score=rule_score,
            rule_reasons=rule_reasons,
            top_candidates=top_candidates,
        )

        try:
            result = call_openai_compatible_chat(
                config=self._config(),
                response_format_json=True,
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

            normalized = self._normalize_response(parsed, fallback=fallback)
            normalized["reviewer_backend"] = "openai_compatible_structured_reviewer"
            normalized["used_llm"] = True
            normalized["llm_client"] = "src.llm.openai_compatible_client"
            normalized["llm_provider"] = (result.get("config") or {}).get("provider")
            normalized["llm_model"] = (result.get("config") or {}).get("model")
            normalized = _context_sensitive_reviewer_downgrade(
                record=record,
                selected_candidate=selected_candidate,
                reviewer_result=normalized,
            )
            return normalized

        except Exception as e:
            fallback["reviewer_backend"] = "openai_compatible_structured_reviewer_failed"
            fallback["used_llm"] = False
            fallback["llm_client"] = "src.llm.openai_compatible_client"
            fallback["rationale"] = (
                fallback.get("rationale", "")
                + f" LLM reviewer failed; using offline rule-consensus review. Error: {type(e).__name__}: {e}"
            ).strip()
            return fallback

    def combine_with_rule_gate(
        self,
        *,
        rule_decision: str,
        reviewer_result: dict[str, Any],
        strategy_hints: dict[str, Any],
    ) -> tuple[str, list[str]]:
        """Hard constraints first, LLM reviewer second, conservative final decision."""
        rule = _coerce_decision(rule_decision, fallback="escalate")
        reviewer = _coerce_decision(reviewer_result.get("decision"), fallback=rule)
        match_type = _coerce_match_type(reviewer_result.get("match_type"))
        confidence = _coerce_confidence(reviewer_result.get("confidence"))
        proxy_allowed = bool(strategy_hints.get("proxy_allowed", False))

        reasons = [
            f"rule_decision:{rule}",
            f"reviewer_decision:{reviewer}",
            f"reviewer_match_type:{match_type}",
            f"reviewer_confidence:{confidence}",
        ]

        if rule == "reject":
            reasons.append("hard_gate:rule_reject_not_overridden_by_reviewer")
            return "reject", reasons

        if reviewer == "reject" or match_type == "invalid":
            reasons.append("reviewer_gate:reject_or_invalid")
            return "reject", reasons

        if match_type == "proxy" and not proxy_allowed:
            reasons.append("hard_gate:proxy_not_allowed")
            return "escalate", reasons

        if reviewer == "escalate":
            reasons.append("reviewer_gate:escalate")
            return "escalate", reasons

        if rule == "escalate" and confidence != "high":
            reasons.append("conservative_gate:rule_escalate_requires_high_confidence_to_accept")
            return "escalate", reasons

        if reviewer == "accept" and confidence in {"high", "medium"}:
            if match_type in {"direct", "proxy"}:
                reasons.append("reviewer_gate:accept")
                return "accept", reasons

        reasons.append("conservative_gate:default_escalate")
        return "escalate", reasons

    def _offline_review(self, **kwargs: Any) -> dict[str, Any]:
        selected = kwargs.get("selected_candidate")
        rule_decision = _coerce_decision(kwargs.get("rule_decision"), fallback="escalate")
        strategy_hints = dict(kwargs.get("strategy_hints") or {})
        proxy_allowed = bool(strategy_hints.get("proxy_allowed", False))
        family = _norm(strategy_hints.get("target_semantic_family"))

        if selected is None:
            decision = "escalate" if proxy_allowed else "reject"
            match_type = "uncertain"
            confidence = "none"
            rationale = "No selected candidate was available for structured review."
        else:
            if rule_decision == "accept":
                decision = "accept"
                confidence = "medium"
            elif rule_decision == "reject":
                decision = "reject"
                confidence = "medium"
            else:
                decision = "escalate"
                confidence = "low"

            match_type = "proxy" if proxy_allowed or family == "bio_input_or_proxy" else "direct"
            rationale = "LLM reviewer unavailable; used deterministic rule-consensus structured review."

        return {
            "reviewer_backend": "offline_rule_consensus_structured_reviewer",
            "used_llm": False,
            "decision": decision,
            "match_type": match_type,
            "confidence": confidence,
            "rationale": rationale,
            "required_human_check": decision != "accept" or match_type == "proxy",
            "proxy_note": "Proxy candidate requires traceable review." if match_type == "proxy" else None,
            "unit_warning": None,
            "semantic_warnings": [],
        }

    def _normalize_response(self, parsed: dict[str, Any], *, fallback: dict[str, Any]) -> dict[str, Any]:
        out = dict(fallback)
        out.update(
            {
                "decision": _coerce_decision(
                    parsed.get("decision"),
                    fallback=fallback.get("decision", "escalate"),
                ),
                "match_type": _coerce_match_type(
                    parsed.get("match_type"),
                    fallback=fallback.get("match_type", "uncertain"),
                ),
                "confidence": _coerce_confidence(
                    parsed.get("confidence"),
                    fallback=fallback.get("confidence", "low"),
                ),
                "rationale": _safe_str(parsed.get("rationale")) or fallback.get("rationale") or "",
                "required_human_check": _safe_bool(
                    parsed.get("required_human_check"),
                    fallback=bool(fallback.get("required_human_check")),
                ),
                "proxy_note": _safe_str(parsed.get("proxy_note")),
                "unit_warning": _safe_str(parsed.get("unit_warning")),
                "semantic_warnings": (
                    parsed.get("semantic_warnings")
                    if isinstance(parsed.get("semantic_warnings"), list)
                    else []
                ),
            }
        )
        return out

    def _build_prompt(self, **kwargs: Any) -> str:
        return f"""
You are the final structured reviewer for mapping LCI records to ecoinvent/Brightway2 datasets.

Return STRICT JSON only with keys:
decision, match_type, confidence, rationale, required_human_check, proxy_note, unit_warning, semantic_warnings

Allowed values:
- decision: accept, reject, escalate
- match_type: direct, proxy, invalid, uncertain
- confidence: high, medium, low

Review policy:
- Be conservative. Escalate when unsure.
- Do not accept a dataset only because the name is lexically similar.
- Check whether the selected candidate represents the requested foreground flow role.
- Prefer market/supply datasets for commodity inputs and utility carriers unless the record clearly needs a production technology.
- Reject or escalate treatment, infrastructure, equipment, transport, or waste datasets when the flow is a material/utility supply.
- For proxy mappings, use match_type=proxy and require human check unless the proxy is clearly harmless and explicitly allowed by strategy_hints.
- Do not override hard rule rejection; use reject if the rule decision already found a severe semantic mismatch.

Payload:
{json.dumps(kwargs, ensure_ascii=False, indent=2)}
""".strip()

    def _parse_response(self, raw: str) -> dict[str, Any]:
        text = str(raw or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text, flags=re.I).strip()
            text = re.sub(r"```$", "", text).strip()

        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Reviewer response was not a JSON object")
        return parsed
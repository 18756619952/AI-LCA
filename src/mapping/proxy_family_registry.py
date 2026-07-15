from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from src.llm.openai_compatible_client import call_openai_compatible_chat
except Exception:  # pragma: no cover
    call_openai_compatible_chat = None


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


@dataclass
class ProxyFamilyClassification:
    proxy_allowed: bool
    proxy_family: str | None = None
    source: str = "none"
    confidence: str = "none"
    reason: str = ""
    llm_used: bool = False
    llm_raw: dict[str, Any] | None = None


class ProxyFamilyRegistry:
    def __init__(self, config_path: str | Path = "config/proxy_families.json"):
        self.config_path = Path(config_path)
        self.config = self._load_config(self.config_path)
        self.families: dict[str, dict[str, Any]] = dict(self.config.get("families") or {})

    @staticmethod
    def _load_config(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {"families": {}}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"families": {}}

    def family(self, name: str | None) -> dict[str, Any] | None:
        if not name:
            return None
        return self.families.get(str(name))

    def classify(
        self,
        *,
        record: Any,
        strategy: Any = None,
        contract: Any = None,
        use_llm: bool = True,
    ) -> ProxyFamilyClassification:
        """Classify a record into a transferable proxy family.

        Priority:
        1. Existing upstream semantic hints, if present.
        2. Category/pattern rules from config.
        3. Optional LLM classification among configured families.
        """
        text_parts = [
            getattr(record, "raw_flow_name", None),
            getattr(record, "canonical_flow_name", None),
            getattr(record, "flow_name", None),
            getattr(record, "stage", None),
            getattr(record, "process_name", None),
            getattr(record, "flow_type", None),
            getattr(record, "object_type", None),
        ]

        hints = {}
        if strategy is not None:
            hints = dict(getattr(strategy, "strategy_hints", {}) or {})
            if hints.get("proxy_allowed") is False:
                return ProxyFamilyClassification(
                    proxy_allowed=False,
                    proxy_family=None,
                    source="mapping_contract_proxy_forbidden",
                    confidence="high",
                    reason="Upstream LLM mapping contract set proxy_allowed=false.",
                    llm_used=False,
                )
            text_parts.extend([
                hints.get("material_class"),
                hints.get("functional_role"),
                hints.get("llm_functional_role"),
                hints.get("target_semantic_family"),
                hints.get("proxy_family"),
            ])

        if contract is not None:
            text_parts.append(getattr(contract, "target_reference_product", None))

        text = _norm(" ".join(str(x) for x in text_parts if x))

        hinted_family = _clean(hints.get("proxy_family") or hints.get("recommended_proxy_family"))
        if hinted_family and hinted_family in self.families:
            fam = self.families[hinted_family]
            return ProxyFamilyClassification(
                proxy_allowed=bool(fam.get("proxy_allowed", True)),
                proxy_family=hinted_family,
                source="semantic_hint",
                confidence="high",
                reason="proxy_family provided by upstream semantic hints",
                llm_used=False,
            )

        # Config rule-based category matching.
        best_family = None
        best_score = 0
        best_reason = ""

        for family_name, fam in self.families.items():
            score = 0
            matched = []

            for cls in fam.get("trigger_semantic_classes", []) or []:
                cls_l = _norm(cls)
                if cls_l and cls_l in text:
                    score += 20
                    matched.append(f"class:{cls}")

            for pattern in fam.get("trigger_name_patterns", []) or []:
                try:
                    if re.search(pattern, text, flags=re.I):
                        score += 25
                        matched.append(f"pattern:{pattern}")
                except re.error:
                    continue

            if score > best_score:
                best_score = score
                best_family = family_name
                best_reason = "; ".join(matched)

        if best_family and best_score >= 20:
            fam = self.families[best_family]
            return ProxyFamilyClassification(
                proxy_allowed=bool(fam.get("proxy_allowed", True)),
                proxy_family=best_family,
                source="config_rule",
                confidence="medium" if best_score < 50 else "high",
                reason=best_reason,
                llm_used=False,
            )

        # Optional LLM classification if rules cannot classify.
        if use_llm and call_openai_compatible_chat is not None and self.families:
            try:
                family_cards = {
                    name: {
                        "label": fam.get("label"),
                        "trigger_semantic_classes": fam.get("trigger_semantic_classes", []),
                        "search_terms": fam.get("search_terms", []),
                        "acceptance_state": fam.get("acceptance_state"),
                        "risk_level": fam.get("risk_level"),
                    }
                    for name, fam in self.families.items()
                }

                prompt = {
                    "task": "Classify an LCI flow into a proxy family if proxy mapping is appropriate.",
                    "record_context": {
                        "text": text,
                        "raw_flow_name": getattr(record, "raw_flow_name", None),
                        "canonical_flow_name": getattr(record, "canonical_flow_name", None),
                        "stage": getattr(record, "stage", None),
                        "flow_type": getattr(record, "flow_type", None),
                        "object_type": getattr(record, "object_type", None),
                        "strategy_hints": hints,
                    },
                    "available_proxy_families": family_cards,
                    "instructions": [
                        "Return JSON only.",
                        "Choose proxy_allowed=false if direct matching is required or no family is appropriate.",
                        "Do not invent database keys or dataset names.",
                        "Return one proxy_family exactly from available_proxy_families if proxy_allowed=true.",
                    ],
                    "schema": {
                        "proxy_allowed": "boolean",
                        "proxy_family": "string or null",
                        "confidence": "high|medium|low|none",
                        "reason": "string"
                    },
                }

                result = call_openai_compatible_chat(
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an LCA mapping assistant. Classify flows into reusable proxy families. Return JSON only.",
                        },
                        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                    ],
                    response_format_json=True,
                )

                if result.get("ok") and isinstance(result.get("json"), dict):
                    data = result["json"]
                    fam_name = _clean(data.get("proxy_family"))
                    proxy_allowed = bool(data.get("proxy_allowed", False))
                    if proxy_allowed and fam_name in self.families:
                        return ProxyFamilyClassification(
                            proxy_allowed=True,
                            proxy_family=fam_name,
                            source="llm_proxy_family_classifier",
                            confidence=_clean(data.get("confidence") or "medium"),
                            reason=_clean(data.get("reason")),
                            llm_used=True,
                            llm_raw=result,
                        )

                    return ProxyFamilyClassification(
                        proxy_allowed=False,
                        proxy_family=None,
                        source="llm_proxy_family_classifier",
                        confidence=_clean(data.get("confidence") or "none"),
                        reason=_clean(data.get("reason")),
                        llm_used=True,
                        llm_raw=result,
                    )

            except Exception as exc:
                return ProxyFamilyClassification(
                    proxy_allowed=False,
                    proxy_family=None,
                    source="llm_proxy_family_classifier_failed",
                    confidence="none",
                    reason=str(exc),
                    llm_used=True,
                    llm_raw=None,
                )

        return ProxyFamilyClassification(
            proxy_allowed=False,
            proxy_family=None,
            source="no_proxy_family",
            confidence="none",
            reason="No proxy family matched.",
            llm_used=False,
        )

    def candidate_matches_family(
        self,
        *,
        family_name: str,
        candidate_name: Any,
        reference_product: Any,
    ) -> tuple[bool, list[str]]:
        fam = self.family(family_name)
        if not fam:
            return False, ["proxy_family_not_found"]

        text = _norm(f"{candidate_name} || {reference_product}")
        reasons = []

        for bad in fam.get("forbidden_candidate_terms", []) or []:
            bad_l = _norm(bad)
            if bad_l and bad_l in text:
                return False, [f"forbidden_candidate_term:{bad}"]

        required = [_norm(x) for x in fam.get("required_candidate_terms", []) or [] if _norm(x)]
        if required and not any(x in text for x in required):
            return False, ["missing_required_candidate_terms"]

        for x in required:
            if x in text:
                reasons.append(f"required_candidate_term:{x}")

        return True, reasons or ["family_candidate_match"]


_REGISTRY_CACHE: ProxyFamilyRegistry | None = None


def load_proxy_family_registry(config_path: str | Path = "config/proxy_families.json") -> ProxyFamilyRegistry:
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None or str(_REGISTRY_CACHE.config_path) != str(config_path):
        _REGISTRY_CACHE = ProxyFamilyRegistry(config_path=config_path)
    return _REGISTRY_CACHE


__all__ = [
    "ProxyFamilyClassification",
    "ProxyFamilyRegistry",
    "load_proxy_family_registry",
]

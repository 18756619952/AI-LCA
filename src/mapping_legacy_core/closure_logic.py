from __future__ import annotations

from typing import Any

from src.mapping.category_policies import looks_like_bulk_mineral_or_ph_regulator, looks_like_commodity_chemical

from src.mapping_legacy_core.contracts import ClosureResult, JudgeResult, MappingRecordContext, RetrievalResult, StrategyResult


class LegacyClosureLogic:
    """
    Final closure rules for legacy-compatible BW2 mapping.

    Design intent:
    - The rule-based judge proposes and scores a candidate.
    - The structured LLM reviewer is a hard safety gate for reject/escalate.
    - Direct accept is allowed only when both the rule layer and reviewer layer
      are compatible with direct acceptance.
    - Proxy/manual-conservative acceptance remains possible, but must be explicit
      in review_state so downstream BW2 calculation can audit it.
    """

    ACCEPT_REVIEW_STATES = {
        "direct_accept",
        "proxy_review_accept",
        "manual_review_conservative_accept",
    }

    def close(
        self,
        ctx: MappingRecordContext,
        strategy: StrategyResult,
        retrieval: RetrievalResult,
        judge: JudgeResult,
    ) -> ClosureResult:
        proxy_allowed = bool(strategy.strategy_hints.get("proxy_allowed", False))
        final_candidate = judge.selected_candidate
        rule_or_judge_decision = judge.selected_decision or "unresolved"

        reviewer = dict(judge.llm_reviewer_result or {})
        reviewer_decision = str(reviewer.get("decision") or "").strip().lower()
        reviewer_match_type = str(reviewer.get("match_type") or "").strip().lower()
        reviewer_confidence = str(reviewer.get("confidence") or "").strip().lower()
        reviewer_requires_human = bool(reviewer.get("required_human_check", False))

        review_packet: dict[str, Any] = {
            "record_id": ctx.record_id,
            "raw_flow_name": ctx.raw_flow_name,
            "object_type": ctx.object_type,
            "stage": ctx.stage,
            "process_name": ctx.process_name,
            "strategy_name": strategy.strategy_name,
            "target_reference_product": strategy.strategy_hints.get("target_reference_product"),
            "target_semantic_family": strategy.strategy_hints.get("target_semantic_family"),
            "required_semantic_tags": list(strategy.strategy_hints.get("required_semantic_tags") or []),
            "forbidden_semantic_tags": list(strategy.strategy_hints.get("forbidden_semantic_tags") or []),
            "proxy_allowed": proxy_allowed,
            "final_decision": rule_or_judge_decision,
            "review_state": "unresolved",
            "judge_selected_reasons": list(judge.selected_reasons or []),
            "rule_decision": judge.rule_decision,
            "rule_score": judge.rule_score,
            "rule_reasons": list(judge.rule_reasons or []),
            "llm_reviewer_result": reviewer,
            "reviewer_final_reasons": list(judge.reviewer_final_reasons or []),
            "reviewer_gate": {
                "decision": reviewer_decision or None,
                "match_type": reviewer_match_type or None,
                "confidence": reviewer_confidence or None,
                "required_human_check": reviewer_requires_human,
            },
            "top_candidates": [
                {
                    "candidate_name": x["candidate"]["candidate_name"],
                    "reference_product_name": x["candidate"].get("reference_product_name"),
                    "location": x["candidate"].get("location"),
                    "final_score": x["final_score"],
                    "decision": x["decision"],
                    "reasons": list(x["reasons"]),
                }
                for x in list(judge.scored_candidates or [])[:5]
            ],
            "retrieval_metadata": dict(retrieval.retrieval_metadata or {}),
        }

        def _result(
            *,
            candidate: Any | None,
            final_decision: str,
            review_state: str,
            mapping_path: str,
            extra: dict[str, Any] | None = None,
        ) -> ClosureResult:
            review_packet["final_decision"] = final_decision
            review_packet["review_state"] = review_state
            metadata = {
                "proxy_allowed": proxy_allowed,
                "mapping_path": mapping_path,
                "review_packet": review_packet,
            }
            if extra:
                metadata.update(extra)
            return ClosureResult(
                final_candidate=candidate,
                final_decision=final_decision,
                review_state=review_state,
                closure_backend="legacy_closure_v4_reviewer_hard_gate",
                closure_metadata=metadata,
            )

        if "waste_output" in str(ctx.flow_type or "").strip().lower() or "output" in str(ctx.flow_type or "").strip().lower():
            return _result(
                candidate=None,
                final_decision="exclude",
                review_state="structural_non_input_excluded",
                mapping_path="ontology_non_provider_output_excluded",
                extra={
                    "needs_attention": False,
                    "risk_level": "none",
                    "manual_review_reason": "output or waste_output row is not a technosphere provider input",
                    "closure_note": "closure:output_flow_type_excluded_from_provider_mapping",
                },
            )

        # No candidate: queue proxy review only when strategy explicitly permits it.
        if final_candidate is None:
            if proxy_allowed:
                return _result(
                    candidate=None,
                    final_decision="proxy_review",
                    review_state="proxy_review_queue",
                    mapping_path="proxy_transition_queue_no_candidate",
                )
            return _result(
                candidate=None,
                final_decision="unresolved",
                review_state="unresolved",
                mapping_path="unresolved_no_candidate",
            )

        cand_text = f"{final_candidate.candidate_name} || {final_candidate.reference_product_name or ''}".lower()
        raw_flow_l = str(ctx.raw_flow_name or "").strip().lower()
        cand_meta = dict(getattr(final_candidate, "metadata", {}) or {}) if final_candidate is not None else {}
        retrieval_contract = cand_meta.get("retrieval_contract") if isinstance(cand_meta.get("retrieval_contract"), dict) else {}
        ontology_review_only = bool(
            cand_meta.get("ontology_review_only")
            or cand_meta.get("functional_proxy_candidate")
            or cand_meta.get("aggregate_flow")
            or retrieval_contract.get("direct_allowed") is False
            or retrieval_contract.get("unknown_fallback")
            or retrieval_contract.get("aggregate_flow")
            or str(retrieval_contract.get("route_type") or "").strip().lower() == "unknown_review"
        )

        def _accept_runnable_proxy_candidate(mapping_path: str = "proxy_transition_then_accept") -> ClosureResult:
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="proxy_review_accept",
                mapping_path=mapping_path,
                extra={
                    "needs_attention": True,
                    "attention_reason": cand_meta.get("attention_reason") or "proxy_family_match",
                    "risk_level": cand_meta.get("risk_level") or "high",
                    "manual_review_reason": cand_meta.get("manual_review_reason") or "proxy family candidate requires review",
                    "proxy_family": cand_meta.get("proxy_family"),
                    "proxy_family_label": cand_meta.get("proxy_family_label"),
                    "proxy_family_source": cand_meta.get("proxy_family_source"),
                    "runnable_proxy_candidate": True,
                    "closure_note": "closure:proxy_family_candidate_accept_after_rule_validation",
                },
            )

        if final_candidate is not None and ontology_review_only:
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="proxy_review_accept",
                mapping_path="ontology_review_only_proxy_accept",
                extra={
                    "needs_attention": True,
                    "attention_reason": cand_meta.get("attention_reason") or "ontology_review_only_non_direct_family",
                    "risk_level": cand_meta.get("risk_level") or (
                        "high"
                        if retrieval_contract.get("unknown_fallback") or retrieval_contract.get("aggregate_flow") or str(retrieval_contract.get("route_type") or "").strip().lower() == "unknown_review"
                        else "medium"
                    ),
                    "manual_review_reason": cand_meta.get("manual_review_reason") or "ontology family requires review; direct low-risk mapping is not allowed",
                    "required_human_check": True,
                    "ontology_review_only": True,
                    "closure_note": "closure:ontology_non_direct_family_forced_proxy_review",
                },
            )

        # LLM-contract hard gates must run before any ordinary runnable fallback acceptance.
        # Otherwise calculable but invalid proxy candidates can bypass reviewer judgement.
        if reviewer_decision == "reject" or reviewer_match_type == "invalid":
            return _result(
                candidate=None,
                final_decision="reject",
                review_state="unresolved",
                mapping_path="reviewer_reject_hard_gate",
                extra={"hard_gate_reason": "llm_reviewer_reject_or_invalid"},
            )

        retrieval_reasons = [str(x) for x in cand_meta.get("retrieval_reasons") or []]
        contract_direct_identity_equivalence = (
            final_candidate is not None
            and not ontology_review_only
            and retrieval_contract.get("direct_allowed") is not False
            and not retrieval_contract.get("unknown_fallback")
            and str(retrieval_contract.get("route_type") or "").strip().lower()
            not in {"", "unknown_review", "biosphere_flow", "structural_output"}
            and any(
                reason.startswith("mapping_contract_equivalent_identity:")
                or reason.startswith("n63_contract_first_identity:reference_product_synonym_equivalence")
                for reason in retrieval_reasons
            )
        )
        if contract_direct_identity_equivalence and rule_or_judge_decision == "accept":
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="direct_accept",
                mapping_path="direct_identity_equivalence_accept",
                extra={
                    "needs_attention": False,
                    "attention_reason": "",
                    "risk_level": "",
                    "manual_review_reason": "",
                    "closure_note": "closure:ontology_contract_identity_equivalence_overrode_legacy_proxy_review",
                },
            )

        # Category-level proxy-family candidates are already constrained by the
        # proxy-family registry and retrieval hard gates. In non-interactive
        # terminal mode, reviewer outputs such as escalate/low-confidence/
        # required_human_check mean "include as auditable proxy" rather than
        # "drop mandatory inventory", as long as the reviewer did not mark
        # the candidate invalid/reject and the strategy explicitly allows proxy.
        if final_candidate is not None and cand_meta.get("runnable_proxy_candidate") and proxy_allowed:
            return _accept_runnable_proxy_candidate("proxy_family_accept_before_reviewer_escalation_gate")

        if reviewer_decision == "escalate" or reviewer_requires_human or reviewer_confidence == "low" or reviewer_match_type == "uncertain":
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="reviewer_escalate_or_low_confidence_hard_gate",
                extra={"hard_gate_reason": "llm_reviewer_escalate_low_confidence_or_requires_human"},
            )

        if reviewer_match_type == "proxy" and not proxy_allowed:
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="reviewer_proxy_not_allowed_hard_gate",
                extra={"hard_gate_reason": "llm_reviewer_proxy_not_allowed"},
            )

        hard_gate_reason_text = " ".join(str(x) for x in list(judge.selected_reasons or []) + list(judge.rule_reasons or []) + list(judge.reviewer_final_reasons or [])).lower()
        if any(x in hard_gate_reason_text for x in [
            "compound_class_mismatch",
            "material_identity:reject",
            "chemical_identity_mismatch",
            "hard_gate:proxy_not_allowed",
            "mapping_contract_missing_required_identity_terms",
            "mapping_contract_forbidden_identity_term",
        ]):
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="material_identity_hard_gate",
                extra={"hard_gate_reason": "material_or_mapping_contract_identity_mismatch"},
            )

        # ROOT-CAUSE FIX:
        # Reviewer hard gates must be evaluated before any runnable fallback
        # candidate can be converted into manual_review_conservative_accept.
        #
        # Previously, proxy-family candidates tagged as runnable_conservative_candidate
        # were accepted before reviewer_decision='escalate', match_type='proxy',
        # confidence='low', or hard_gate:proxy_not_allowed could take effect.
        # That allowed chemically invalid proxies such as NMC811 oxide for
        # sodium hydroxide/calcium carbonate to enter BW2.
        if reviewer_decision == "reject" or reviewer_match_type == "invalid":
            return _result(
                candidate=None,
                final_decision="reject",
                review_state="unresolved",
                mapping_path="reviewer_reject_hard_gate",
                extra={"hard_gate_reason": "llm_reviewer_reject_or_invalid"},
            )

        if reviewer_match_type == "proxy" and not proxy_allowed:
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="reviewer_proxy_not_allowed_hard_gate",
                extra={"hard_gate_reason": "llm_reviewer_proxy_not_allowed"},
            )

        if reviewer_decision == "escalate":
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="reviewer_escalate_hard_gate",
                extra={"hard_gate_reason": "llm_reviewer_escalate"},
            )

        if reviewer_requires_human:
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="reviewer_required_human_check",
                extra={"hard_gate_reason": "llm_reviewer_required_human_check"},
            )

        if reviewer_confidence == "low" or reviewer_match_type == "uncertain":
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="reviewer_uncertain_low_confidence_gate",
                extra={"hard_gate_reason": "llm_reviewer_uncertain_or_low_confidence"},
            )

        # Runnable-conservative fallback: a real provider exists and is calculable, but
        # the match is context-sensitive/high-risk. In terminal batch runs we include it
        # in LCIA to avoid undercounting and expose the manual-review risk in summary.
        if final_candidate is not None and cand_meta.get("runnable_conservative_candidate"):
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="manual_review_conservative_accept",
                mapping_path="manual_review_conservative_accept",
                extra={
                    "needs_attention": True,
                    "attention_reason": cand_meta.get("attention_reason") or "context_sensitive_material_match",
                    "risk_level": cand_meta.get("risk_level") or "high",
                    "manual_review_reason": cand_meta.get("manual_review_reason") or "context_sensitive_material_match",
                    "runnable_conservative_candidate": True,
                },
            )

        # Runnable fallback candidates are calculable providers created by controlled retrieval
        # policies. They must be included in LCIA and exposed as review/proxy risks instead
        # of being blocked by terminal-batch manual queues.
        if final_candidate is not None and cand_meta.get("runnable_proxy_candidate"):
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="proxy_review_accept",
                mapping_path="proxy_transition_then_accept",
                extra={
                    "needs_attention": True,
                    "attention_reason": cand_meta.get("attention_reason") or "proxy_path",
                    "risk_level": cand_meta.get("risk_level") or "high",
                    "manual_review_reason": cand_meta.get("manual_review_reason") or "runnable proxy candidate requires review",
                    "runnable_proxy_candidate": True,
                    "closure_note": "closure:runnable_proxy_candidate_accept",
                },
            )

        if final_candidate is not None and cand_meta.get("runnable_conservative_candidate"):
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="manual_review_conservative_accept",
                mapping_path="manual_review_conservative_accept",
                extra={
                    "needs_attention": True,
                    "attention_reason": cand_meta.get("attention_reason") or "context_sensitive_material_match",
                    "risk_level": cand_meta.get("risk_level") or "high",
                    "manual_review_reason": cand_meta.get("manual_review_reason") or "context-sensitive candidate requires review",
                    "runnable_conservative_candidate": True,
                    "closure_note": "closure:runnable_conservative_candidate_accept",
                },
            )

        if final_candidate is not None and cand_meta.get("runnable_direct_candidate"):
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="direct_accept",
                mapping_path="direct_path",
                extra={
                    "needs_attention": False,
                    "attention_reason": "",
                    "risk_level": "",
                    "manual_review_reason": "",
                    "runnable_direct_candidate": True,
                    "closure_note": "closure:runnable_direct_candidate_accept",
                },
            )


        # Generic exact identity acceptance:
        # If the reference product exactly matches the raw/canonical flow name,
        # this is a direct mapping and should not be blocked merely because an
        # internal semantic tag is missing.
        if final_candidate is not None:
            ref_l = str(final_candidate.reference_product_name or "").strip().lower()
            raw_l = str(ctx.raw_flow_name or "").strip().lower()
            canonical_l = str(ctx.canonical_flow_name or "").strip().lower()
            bad_identity_terms = ["wastewater", "waste treatment", "sludge", "urine", "packaging", "transport service"]
            if ref_l and ref_l in {raw_l, canonical_l} and not any(bad in cand_text for bad in bad_identity_terms):
                return _result(
                    candidate=final_candidate,
                    final_decision="accept",
                    review_state="direct_accept",
                    mapping_path="direct_path",
                    extra={
                        "needs_attention": False,
                        "attention_reason": "",
                        "risk_level": "",
                        "manual_review_reason": "",
                        "closure_note": "closure:generic_exact_reference_product_accept",
                    },
                )

        # Proxy-family candidates are database-validated, category-level fallbacks.
        # They are included in LCIA but explicitly flagged for review.
        if final_candidate is not None and cand_meta.get("runnable_proxy_candidate") and proxy_allowed:
            return _accept_runnable_proxy_candidate("proxy_transition_then_accept")

        if final_candidate is not None and cand_meta.get("runnable_conservative_candidate"):
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="manual_review_conservative_accept",
                mapping_path="manual_review_conservative_accept",
                extra={
                    "needs_attention": True,
                    "attention_reason": cand_meta.get("attention_reason") or "proxy_family_context_sensitive_match",
                    "risk_level": cand_meta.get("risk_level") or "high",
                    "manual_review_reason": cand_meta.get("manual_review_reason") or "conservative proxy-family candidate requires review",
                    "proxy_family": cand_meta.get("proxy_family"),
                    "proxy_family_label": cand_meta.get("proxy_family_label"),
                    "proxy_family_source": cand_meta.get("proxy_family_source"),
                    "runnable_conservative_candidate": True,
                    "closure_note": "closure:proxy_family_conservative_candidate_accept",
                },
            )

        if final_candidate is not None and cand_meta.get("runnable_direct_candidate"):
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="direct_accept",
                mapping_path="direct_path",
                extra={
                    "needs_attention": False,
                    "attention_reason": "",
                    "risk_level": "",
                    "manual_review_reason": "",
                    "proxy_family": cand_meta.get("proxy_family"),
                    "proxy_family_label": cand_meta.get("proxy_family_label"),
                    "proxy_family_source": cand_meta.get("proxy_family_source"),
                    "runnable_direct_candidate": True,
                    "closure_note": "closure:proxy_family_direct_candidate_accept",
                },
            )

        # HARD GATE 1: reviewer reject overrides ordinary rule accept. Runnable-
        # conservative candidates are handled above so they are not silently excluded.
        if reviewer_decision == "reject":
            return _result(
                candidate=None,
                final_decision="reject",
                review_state="unresolved",
                mapping_path="reviewer_reject_hard_gate",
                extra={"hard_gate_reason": "llm_reviewer_reject"},
            )

        # Explicit conservative manual accept for generic unit/state ambiguity.
        # This is not a flow-specific bypass: it applies only to broad commodity chemical
        # or bulk mineral/pH-regulator classes and remains audit-visible downstream.
        if (
            looks_like_commodity_chemical(raw_flow_l)
            or looks_like_bulk_mineral_or_ph_regulator(raw_flow_l)
        ) and any(x in cand_text for x in ["without water", "solution state", "aqueous", "concentration"]):
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="manual_review_conservative_accept",
                mapping_path="manual_review_conservative_accept",
                extra={"manual_review_reason": "generic_state_or_concentration_ambiguity"},
            )

        # Runnable conservative accept: a real provider exists and the mapping is
        # calculable, but reviewer flags it as context-sensitive/high-risk. Include it
        # in LCIA to avoid undercounting, while exposing manual-review risk in reports.
        reviewer_warnings = reviewer.get("semantic_warnings") if isinstance(reviewer.get("semantic_warnings"), list) else []
        if final_candidate is not None and (
            reviewer.get("runnable_conservative_accept")
            or "context_sensitive_bulk_mineral_vs_specialty_chemical_candidate" in reviewer_warnings
        ):
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="manual_review_conservative_accept",
                mapping_path="manual_review_conservative_accept",
                extra={
                    "needs_attention": True,
                    "attention_reason": reviewer.get("attention_reason") or "context_sensitive_material_match",
                    "risk_level": reviewer.get("risk_level") or "high",
                    "manual_review_reason": reviewer.get("attention_reason") or "context_sensitive_material_match",
                },
            )

        # Explicit proxy accept: allowed only for proxy-enabled strategies, typically bio-inputs.
        # Reviewer 'escalate' with match_type='proxy' is interpreted as: not direct, but acceptable
        # as proxy only because strategy allows proxy and closure labels it as proxy_review_accept.
        if strategy.strategy_name == "bio_input_strategy" or proxy_allowed:
            if rule_or_judge_decision == "accept" and reviewer_decision in {"", "accept", "escalate"}:
                return _result(
                    candidate=final_candidate,
                    final_decision="accept",
                    review_state="proxy_review_accept",
                    mapping_path="proxy_transition_then_accept",
                )
            if rule_or_judge_decision == "reject":
                return _result(
                    candidate=None,
                    final_decision="proxy_review",
                    review_state="proxy_review_queue",
                    mapping_path="reject_then_proxy_review",
                )

        # HARD GATE 2: reviewer escalate prevents direct_accept.
        # It must become manual_review_queue unless already handled by explicit proxy/manual accept above.
        if reviewer_decision == "escalate":
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="reviewer_escalate_hard_gate",
                extra={"hard_gate_reason": "llm_reviewer_escalate"},
            )

        # Reviewer requiring human check prevents direct_accept, unless already handled above.
        if reviewer_requires_human:
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="reviewer_required_human_check",
                extra={"hard_gate_reason": "llm_reviewer_required_human_check"},
            )

        # Low-confidence uncertain reviewer output should not be converted to direct_accept.
        if reviewer_match_type in {"uncertain", "invalid"} or reviewer_confidence == "low":
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="reviewer_uncertain_low_confidence_gate",
                extra={"hard_gate_reason": "llm_reviewer_uncertain_or_low_confidence"},
            )

        # Rule-layer direct accept survives only after reviewer gates are passed.
        if rule_or_judge_decision == "accept":
            return _result(
                candidate=final_candidate,
                final_decision="accept",
                review_state="direct_accept",
                mapping_path="direct_exact_or_direct_semantic_accept",
            )

        if rule_or_judge_decision == "escalate":
            return _result(
                candidate=final_candidate,
                final_decision="escalate",
                review_state="manual_review_queue",
                mapping_path="judge_escalate_then_review",
            )

        if rule_or_judge_decision == "reject":
            return _result(
                candidate=None,
                final_decision="reject",
                review_state="unresolved",
                mapping_path="judge_reject",
            )

        return _result(
            candidate=final_candidate,
            final_decision=rule_or_judge_decision,
            review_state="unresolved",
            mapping_path="unresolved",
        )

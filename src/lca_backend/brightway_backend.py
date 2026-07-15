from __future__ import annotations
# N69A_BACKEND_USES_CORE_UNIT_REGISTRY_V1
# N67_PROVIDER_DIRECTION_INFERENCE_AND_UNIT_ALIAS_V1
# N66_BACKEND_CONSUMES_RESOLVED_CONVERSION_GAPS_V1

from dataclasses import dataclass
from typing import Any
import re

import bw2calc as bc
import bw2data as bd

from src.input_processing.schema import ContributionItem, LCAResult, LCIRecord, StructuredLCI
from src.biosphere.biosphere_mapper import BiosphereMapper
from src.normalization.unit_bridge_registry import find_unit_bridge
from src.core.unit_registry import canonical_unit, deterministic_unit_factor
from src.policies.system_boundary_policy import is_productivity_or_context_parameter


FOSSIL_CO2_FALLBACK_BIOSPHERE_KEY = ("biosphere3", "aa7cac3a-3625-41d4-bc54-33e2cf11ec46")


@dataclass
class ResolvedProvider:
    key: tuple[str, str]
    database: str
    code: str
    name: str
    reference_product: str | None
    location: str | None
    unit: str | None
    resolution_route: str = "unknown"
    expected_candidate_id: str | None = None
    provider_audit: dict[str, Any] | None = None


class BrightwayBackend:
    """
    Brightway2 backend for the LLM-LCA pipeline.

    This version enforces a stricter mapping-to-provider contract:
    1. If metadata.mapped_candidate_id is available, use it as the canonical
       Brightway dataset code and resolve the provider by exact key first.
    2. Name/reference/location fallback is allowed only when no candidate_id is
       available, or when strict_provider_id_match is disabled.
    3. Each foreground exchange records an audit block showing the mapped
       candidate and the provider actually used.
    4. Hotspots are computed by real Brightway2 LCIA contribution reruns for
       each foreground exchange, not by amount-proportional proxy allocation.
    """

    def __init__(self, config: Any):
        self.config = config
        self.background_db_name = str(config.lca.database_name)
        self.foreground_db_name = str(
            getattr(config.lca, "brightway_foreground_db", "llm_lca_foreground")
        )
        self.contribution_db_name = str(
            getattr(config.lca, "brightway_contribution_db", f"{self.foreground_db_name}_contribution")
        )
        self.project_name = str(getattr(config.lca, "brightway_project", "default"))
        self.method_spec = getattr(config.lca, "impact_method", None)
        self.strict_provider_id_match = bool(
            getattr(config.lca, "strict_provider_id_match", True)
        )
        self.product_name = None
        self.biosphere_mapper = BiosphereMapper(llm_assisted=True)

    def run(self, structured_lci: StructuredLCI) -> LCAResult:
        self.product_name = structured_lci.product_name
        bd.projects.set_current(self.project_name)

        if self.background_db_name not in bd.databases:
            raise RuntimeError(
                f"Brightway2 background database '{self.background_db_name}' is not available "
                f"in project '{self.project_name}'. Available databases: {list(bd.databases)}"
            )

        bg_db = bd.Database(self.background_db_name)

        method = self._resolve_method(self.method_spec)
        fg_key, provider_hits, bridge_messages, provider_audit, fuel_combustion_audit = self._build_foreground_database(
            structured_lci, bg_db, method
        )
        brightway_total = self._run_lca_total(fg_key, method)
        external_hits = [hit for hit in provider_hits if hit.get("exchange_type") == "external_factor"]
        external_total = float(sum(float(hit.get("converted_amount") or 0.0) for hit in external_hits))
        total = float(brightway_total + external_total)
        stage_contribs, flow_contribs, contribution_audit = self._build_brightway_contribution_hotspots(
            provider_hits=provider_hits,
            method=method,
            total_impact=total,
        )

        return LCAResult(
            total_impact=total,
            impact_unit=self._method_unit(method),
            method_name=self._method_name(method),
            stage_contributions=stage_contribs,
            flow_contributions=flow_contribs,
            metadata={
                "calculation_backend": "brightway2",
                "calculation_mode": "brightway2_foreground_exact_provider_plus_biosphere_plus_real_contribution",
                "background_database": self.background_db_name,
                "foreground_database": self.foreground_db_name,
                "contribution_database": self.contribution_db_name,
                "foreground_process_key": fg_key,
                "impact_method": method,
                "brightway_total_impact": brightway_total,
                "external_factor_total_impact": external_total,
                "strict_provider_id_match": self.strict_provider_id_match,
                "provider_hits": provider_hits,
                "provider_audit": provider_audit,
                "bridge_messages": bridge_messages,
                "contribution_audit": contribution_audit,
                "fuel_combustion_carbon_balance_audit": fuel_combustion_audit,
            },
        )

    def _build_foreground_database(
        self, structured_lci: StructuredLCI, bg_db: bd.Database, method: Any
    ) -> tuple[tuple[str, str], list[dict[str, Any]], list[str], list[dict[str, Any]], dict[str, Any]]:
        db = bd.Database(self.foreground_db_name)
        process_code = self._slug(f"{structured_lci.product_name}_foreground_process")
        dataset_key = (self.foreground_db_name, process_code)

        exchanges: list[dict[str, Any]] = []
        provider_hits: list[dict[str, Any]] = []
        provider_audit: list[dict[str, Any]] = []
        bridge_messages: list[str] = []

        if self.foreground_db_name not in bd.databases:
            db.register()

        exchanges.append(
            {
                "input": dataset_key,
                "amount": 1.0,
                "type": "production",
                "name": structured_lci.product_name,
                "unit": structured_lci.functional_unit or "unit",
            }
        )

        for record in structured_lci.records:
            blocked, block_reason = self._record_blocked_by_final_eligibility_gate(record)
            if blocked:
                provider_audit.append({
                    "record_id": getattr(record, "record_id", None),
                    "flow_name": getattr(record, "flow_name", None),
                    "exchange_type": "excluded_before_bw2",
                    "final_eligibility_gate": "blocked",
                    "reason": block_reason,
                    "original_unit": getattr(record, "unit", None),
                })
                continue

            if self._is_biosphere_record(record):
                omission_audit = self._biosphere_omission_for_selected_method(record, method)
                if omission_audit is not None:
                    provider_audit.append(omission_audit)
                    provider_hits.append(
                        {
                            **omission_audit,
                            "provider_name": omission_audit.get("omitted_indicator_name"),
                            "provider_key": None,
                            "provider_unit": getattr(record, "unit", None),
                            "reference_product": None,
                            "location": None,
                            "converted_amount": 0.0,
                            "original_amount": float(getattr(record, "amount", 0.0)),
                            "original_unit": getattr(record, "unit", None),
                            "stage": getattr(record, "stage", None),
                            "mapped_candidate_id": None,
                            "provider_resolution_route": omission_audit.get("resolution_route"),
                            "provider_id_consistent": True,
                        }
                    )
                    continue

                biosphere_result = self.biosphere_mapper.map_record(record)
                if not biosphere_result.ok or biosphere_result.key is None or biosphere_result.amount is None:
                    _llm_lca_biosphere_resolved = _llm_lca_resolve_failed_biosphere_result(
                        record=record,
                        biosphere_result=biosphere_result,
                        amount=None,
                    )
                    if getattr(_llm_lca_biosphere_resolved, "status", None) == "ok":
                        biosphere_result = _llm_lca_biosphere_resolved
                    else:
                        raise RuntimeError(
                            "Brightway2 biosphere mapping failed for direct emission record; "
                            f"database_grounded_resolver={_llm_lca_biosphere_resolved}"
                        )

                review_meta = self._extract_review_metadata(record)
                audit = dict(biosphere_result.audit or {})
                audit.update(
                    {
                        "record_id": getattr(record, "record_id", None),
                        "flow_name": getattr(record, "flow_name", None),
                        "exchange_type": "biosphere",
                        "actual_biosphere_key": biosphere_result.key,
                        "actual_biosphere_name": biosphere_result.name,
                        "actual_biosphere_categories": biosphere_result.categories,
                        "actual_unit": biosphere_result.unit,
                        **review_meta,
                    }
                )
                provider_audit.append(audit)
                if biosphere_result.audit.get("unit_note"):
                    bridge_messages.append(biosphere_result.audit["unit_note"])

                exchanges.append(
                    {
                        "input": biosphere_result.key,
                        "amount": float(biosphere_result.amount),
                        "type": "biosphere",
                        "name": biosphere_result.name,
                        "unit": biosphere_result.unit or "kilogram",
                        "comment": getattr(record, "comment", None),
                        "record_id": getattr(record, "record_id", None),
                        "stage": getattr(record, "stage", None),
                        "original_unit": getattr(record, "unit", None),
                        "biosphere_selection_source": biosphere_result.selection_source,
                        **review_meta,
                    }
                )
                provider_hits.append(
                    {
                        "record_id": getattr(record, "record_id", None),
                        "flow_name": getattr(record, "flow_name", None),
                        "exchange_type": "biosphere",
                        "biosphere_name": biosphere_result.name,
                        "biosphere_key": biosphere_result.key,
                        "biosphere_categories": biosphere_result.categories,
                        "provider_name": biosphere_result.name,
                        "provider_key": biosphere_result.key,
                        "provider_unit": biosphere_result.unit or "kilogram",
                        "reference_product": None,
                        "location": None,
                        "converted_amount": float(biosphere_result.amount),
                        "original_amount": float(getattr(record, "amount", 0.0)),
                        "original_unit": getattr(record, "unit", None),
                        "stage": getattr(record, "stage", None),
                        "mapped_candidate_id": None,
                        "provider_resolution_route": "biosphere_direct_emission_mapping",
                        "provider_id_consistent": True,
                        "biosphere_mapping_audit": biosphere_result.audit,
                        **review_meta,
                    }
                )
                continue

            if self._is_external_factor_record(record):
                external = self._external_factor_contribution(record)
                review_meta = self._extract_review_metadata(record)
                audit = {
                    "record_id": getattr(record, "record_id", None),
                    "flow_name": getattr(record, "flow_name", None),
                    "exchange_type": "external_factor",
                    "source": "source_alignment_external_factor",
                    "external_factor": external.get("external_factor"),
                    "original_amount": external.get("original_amount"),
                    "original_unit": external.get("original_unit"),
                    "contribution_value": external.get("contribution_value"),
                    **review_meta,
                }
                provider_audit.append(audit)
                provider_hits.append(
                    {
                        "record_id": getattr(record, "record_id", None),
                        "flow_name": getattr(record, "flow_name", None),
                        "exchange_type": "external_factor",
                        "provider_name": "source-alignment external factor",
                        "provider_key": None,
                        "provider_unit": external.get("factor_unit"),
                        "reference_product": None,
                        "location": None,
                        "converted_amount": float(external.get("contribution_value") or 0.0),
                        "original_amount": external.get("original_amount"),
                        "original_unit": external.get("original_unit"),
                        "stage": getattr(record, "stage", None),
                        "mapped_candidate_id": None,
                        "provider_resolution_route": "source_alignment_external_factor",
                        "provider_id_consistent": True,
                        "external_factor": external.get("external_factor"),
                        **review_meta,
                    }
                )
                continue

            provider = self._resolve_provider_from_record(record, bg_db)
            if provider is None:
                raise RuntimeError(
                    f"Brightway2 backend could not resolve provider for record "
                    f"{getattr(record, 'record_id', None)} / {getattr(record, 'flow_name', None)}"
                )

            review_meta = self._extract_review_metadata(record)

            converted_amount, bridge_note = self._convert_amount_for_provider(
                record, provider
            )
            converted_amount, sign_audit = self._apply_brightway_provider_sign_convention(
                record,
                provider,
                converted_amount,
            )
            if bridge_note:
                bridge_messages.append(bridge_note)
            if sign_audit:
                bridge_messages.append(sign_audit["note"])

            audit = dict(provider.provider_audit or {})
            audit.update(
                {
                    "record_id": getattr(record, "record_id", None),
                    "flow_name": getattr(record, "flow_name", None),
                    "exchange_type": "technosphere",
                    "actual_provider_key": provider.key,
                    "actual_provider_name": provider.name,
                    "actual_reference_product": provider.reference_product,
                    "actual_location": provider.location,
                    "actual_unit": provider.unit,
                    "resolution_route": provider.resolution_route,
                    "provider_sign_convention": sign_audit,
                    "provider_id_consistent": (
                        not provider.expected_candidate_id
                        or provider.expected_candidate_id == provider.code
                    ),
                    **review_meta,
                }
            )
            provider_audit.append(audit)

            exchanges.append(
                {
                    "input": provider.key,
                    "amount": converted_amount,
                    "type": "technosphere",
                    "name": getattr(record, "flow_name", None),
                    "unit": provider.unit,
                    "comment": getattr(record, "comment", None),
                    "record_id": getattr(record, "record_id", None),
                    "stage": getattr(record, "stage", None),
                    "original_unit": getattr(record, "unit", None),
                    "provider_resolution_route": provider.resolution_route,
                    "mapped_candidate_id": provider.expected_candidate_id,
                    **review_meta,
                }
            )
            provider_hits.append(
                {
                    "record_id": getattr(record, "record_id", None),
                    "flow_name": getattr(record, "flow_name", None),
                    "exchange_type": "technosphere",
                    "provider_name": provider.name,
                    "provider_key": provider.key,
                    "provider_unit": provider.unit,
                    "reference_product": provider.reference_product,
                    "location": provider.location,
                    "converted_amount": converted_amount,
                    "provider_sign_convention": sign_audit,
                    "original_amount": float(getattr(record, "amount", 0.0)),
                    "original_unit": getattr(record, "unit", None),
                    "stage": getattr(record, "stage", None),
                    "mapped_candidate_id": provider.expected_candidate_id,
                    "provider_resolution_route": provider.resolution_route,
                    "provider_id_consistent": (
                        not provider.expected_candidate_id
                        or provider.expected_candidate_id == provider.code
                    ),
                    **review_meta,
                }
            )

        fuel_combustion_audit = self._apply_fuel_combustion_carbon_balance(
            structured_lci=structured_lci,
            exchanges=exchanges,
            provider_hits=provider_hits,
            provider_audit=provider_audit,
        )

        db.write(
            {
                dataset_key: {
                    "name": f"{structured_lci.product_name} foreground process",
                    "reference product": structured_lci.product_name,
                    "unit": structured_lci.functional_unit or "unit",
                    "location": "GLO",
                    "database": self.foreground_db_name,
                    "code": process_code,
                    "type": "process",
                    "exchanges": exchanges,
                }
            }
        )
        return dataset_key, provider_hits, bridge_messages, provider_audit, fuel_combustion_audit

    def _record_metadata(self, record: Any) -> dict[str, Any]:
        meta = getattr(record, "metadata", {}) or {}
        return meta if isinstance(meta, dict) else {}

    def _is_external_factor_record(self, record: Any) -> bool:
        meta = self._record_metadata(record)
        factor = meta.get("external_factor") if isinstance(meta.get("external_factor"), dict) else {}
        policy = meta.get("calculation_policy") if isinstance(meta.get("calculation_policy"), dict) else {}
        return bool(
            factor.get("factor_value") is not None
            or factor.get("value") is not None
            or policy.get("calculation_route") in {"literature_imputed_factor", "engineering_estimate_factor", "source_alignment_external_factor"}
            or str(meta.get("bw2_inclusion_status") or "").strip().lower() == "included_external_factor"
        )

    def _external_factor_contribution(self, record: Any) -> dict[str, Any]:
        meta = self._record_metadata(record)
        factor = meta.get("external_factor") if isinstance(meta.get("external_factor"), dict) else {}
        raw_value = factor.get("factor_value", factor.get("value"))
        try:
            factor_value = float(raw_value)
        except Exception as exc:
            raise RuntimeError(
                f"External factor missing numeric factor_value for record "
                f"{getattr(record, 'record_id', None)} / {getattr(record, 'flow_name', None)}"
            ) from exc
        if factor.get("factor_base_amount") not in (None, ""):
            amount = float(factor.get("factor_base_amount"))
        else:
            amount = float(getattr(record, "amount", 0.0))
        contribution = amount * factor_value
        return {
            "original_amount": amount,
            "original_unit": getattr(record, "unit", None),
            "factor_value": factor_value,
            "factor_unit": factor.get("factor_unit") or factor.get("unit"),
            "contribution_value": contribution,
            "external_factor": factor,
        }

    def _record_blocked_by_final_eligibility_gate(self, record: Any) -> tuple[bool, str | None]:
        meta = self._record_metadata(record)
        inclusion = str(meta.get("bw2_inclusion_status") or "").strip().lower()
        reason = str(meta.get("bw2_inclusion_reason") or "").strip().lower()
        direction = str(getattr(record, "direction", "") or "").strip().lower()
        flow_type = str(getattr(record, "flow_type", "") or "").strip().lower()
        name = str(getattr(record, "flow_name", "") or "").strip().lower()

        if inclusion == "excluded":
            return True, reason or "metadata_marked_excluded"
        if self._is_source_alignment_credit_record(record):
            return False, None
        if self._is_waste_treatment_service_record(record, provider=None):
            return False, None
        if direction == "output":
            return True, "direction_output_not_technosphere_input"
        if flow_type in {"product", "reference_product", "main_product", "co_product", "coproduct", "co-product", "byproduct", "by-product"}:
            return True, "product_or_coproduct_flow_type_not_technosphere_input"
        if "co-product" in name or "coproduct" in name or "byproduct" in name or "by-product" in name:
            return True, "product_or_coproduct_name_not_technosphere_input"
        if is_productivity_or_context_parameter({
            "unit": getattr(record, "unit", None),
            "flow_name": getattr(record, "flow_name", None),
            "flow_type": getattr(record, "flow_type", None),
            "direction": getattr(record, "direction", None),
        }):
            return True, "productivity_or_context_parameter_not_brightway_exchange"
        conv = meta.get("conversion_gap_resolution") if isinstance(meta.get("conversion_gap_resolution"), dict) else {}
        gaps = conv.get("gaps") or [] if isinstance(conv, dict) else []
        for gap in gaps:
            if not isinstance(gap, dict):
                continue
            if gap.get("status") in {"blocked_invalid_conversion", "unresolved_conversion_gap"}:
                return True, f"conversion_gap_{gap.get('status')}"
        return False, None

    def _is_source_alignment_credit_record(self, record: Any) -> bool:
        record_id = str(getattr(record, "record_id", "") or "").strip().lower()
        if record_id.startswith("source_credit_"):
            return True

        meta = self._record_metadata(record)
        semantic_contract = meta.get("semantic_contract") if isinstance(meta.get("semantic_contract"), dict) else {}
        semantic_profile = meta.get("semantic_profile") if isinstance(meta.get("semantic_profile"), dict) else {}
        calculation_policy = meta.get("calculation_policy") if isinstance(meta.get("calculation_policy"), dict) else {}
        lci_first_decision = meta.get("lci_first_computability_decision") if isinstance(meta.get("lci_first_computability_decision"), dict) else {}
        decision_contract = lci_first_decision.get("audit", {}).get("contract", {}) if isinstance(lci_first_decision.get("audit"), dict) else {}
        provider_family_contract = meta.get("provider_family_contract") if isinstance(meta.get("provider_family_contract"), dict) else {}
        parts = [
            meta.get("semantic_class"),
            meta.get("semantic_category"),
            semantic_contract.get("semantic_class"),
            semantic_contract.get("calculation_route"),
            semantic_profile.get("semantic_class"),
            calculation_policy.get("calculation_route"),
            calculation_policy.get("mapping_quality"),
            calculation_policy.get("policy_source"),
            lci_first_decision.get("calculation_route"),
            lci_first_decision.get("final_status"),
            decision_contract.get("calculation_route"),
            decision_contract.get("provider_family"),
            provider_family_contract.get("flow_family"),
            provider_family_contract.get("route_type"),
        ]
        joined = " ".join(str(x or "") for x in parts).lower()
        return (
            "source_alignment_avoided_product_credit" in joined
            or "source_alignment_generated_credit_exchange" in joined
            or "source_credit_provider" in joined
        )

    def _is_waste_treatment_service_record(
        self,
        record: Any,
        provider: ResolvedProvider | None = None,
    ) -> bool:
        meta = self._record_metadata(record)
        semantic_contract = meta.get("semantic_contract") if isinstance(meta.get("semantic_contract"), dict) else {}
        provider_contract = meta.get("provider_family_contract") if isinstance(meta.get("provider_family_contract"), dict) else {}
        mapping_contract = meta.get("mapping_contract") if isinstance(meta.get("mapping_contract"), dict) else {}
        nested_provider_contract = mapping_contract.get("provider_family_contract") if isinstance(mapping_contract.get("provider_family_contract"), dict) else {}
        calculation_policy = meta.get("calculation_policy") if isinstance(meta.get("calculation_policy"), dict) else {}
        parts = [
            getattr(record, "flow_name", None),
            getattr(record, "flow_type", None),
            getattr(record, "direction", None),
            meta.get("semantic_class"),
            meta.get("semantic_category"),
            semantic_contract.get("semantic_class"),
            provider_contract.get("flow_family"),
            provider_contract.get("route_type"),
            nested_provider_contract.get("flow_family"),
            nested_provider_contract.get("route_type"),
            calculation_policy.get("calculation_route"),
        ]
        if provider is not None:
            parts.extend([provider.name, provider.reference_product, provider.unit])
        text = " ".join(str(x or "") for x in parts).lower()
        if "source_alignment_avoided_product_credit" in text:
            return False
        if "waste_treatment_or_disposal" in text or "waste_treatment_service" in text:
            return True
        provider_text = " ".join(
            str(x or "")
            for x in (
                provider.name if provider else "",
                provider.reference_product if provider else "",
            )
        ).lower()
        return bool(
            provider is not None
            and (
                "treatment of" in provider_text
                or "market for waste" in provider_text
            )
            and any(token in provider_text for token in ("waste", "landfill", "incineration", "sewage", "sludge"))
        )

    def _apply_brightway_provider_sign_convention(
        self,
        record: Any,
        provider: ResolvedProvider,
        converted_amount: float,
    ) -> tuple[float, dict[str, Any] | None]:
        if self._is_source_alignment_credit_record(record):
            if converted_amount <= 0:
                return converted_amount, {
                    "status": "already_source_credit_negative_demand",
                    "rule": "source_alignment_avoided_product_credit_sign",
                    "converted_amount_before_sign": converted_amount,
                    "converted_amount_after_sign": converted_amount,
                    "note": (
                        "Source-alignment avoided-product credit already used a non-positive "
                        "foreground demand sign; no sign adjustment applied."
                    ),
                }
            adjusted = -abs(float(converted_amount))
            return adjusted, {
                "status": "applied_source_credit_negative_demand",
                "rule": "source_alignment_avoided_product_credit_sign",
                "converted_amount_before_sign": converted_amount,
                "converted_amount_after_sign": adjusted,
                "note": (
                    "Applied avoided-product source-credit sign convention: "
                    f"{getattr(record, 'flow_name', None)} {converted_amount} {provider.unit or ''} "
                    f"-> {adjusted} {provider.unit or ''}."
                ),
            }
        if not self._is_waste_treatment_service_record(record, provider):
            return converted_amount, None
        if converted_amount <= 0:
            return converted_amount, {
                "status": "already_brightway_waste_treatment_demand_sign",
                "rule": "ecoinvent_waste_treatment_service_negative_demand",
                "converted_amount_before_sign": converted_amount,
                "converted_amount_after_sign": converted_amount,
                "note": (
                    "Waste treatment service exchange already used non-positive "
                    "Brightway demand sign; no sign adjustment applied."
                ),
            }
        adjusted = -abs(float(converted_amount))
        return adjusted, {
            "status": "applied_brightway_waste_treatment_demand_sign",
            "rule": "ecoinvent_waste_treatment_service_negative_demand",
            "converted_amount_before_sign": converted_amount,
            "converted_amount_after_sign": adjusted,
            "note": (
                "Applied Brightway/ecoinvent waste-treatment sign convention: "
                f"{getattr(record, 'flow_name', None)} {converted_amount} {provider.unit or ''} "
                f"-> {adjusted} {provider.unit or ''}."
            ),
        }

    def _is_biosphere_record(self, record: Any) -> bool:
        direction = str(getattr(record, "direction", "") or "").strip().lower()
        flow_type = str(getattr(record, "flow_type", "") or "").strip().lower()
        name = str(getattr(record, "flow_name", "") or "").strip().lower()
        meta = self._record_metadata(record)
        if meta.get("biosphere_exchange_candidate"):
            return True
        # Do not classify CO2/CH4/N2O input rows as biosphere by name alone.
        if direction in {"emission", "output_to_environment", "air", "water", "soil"}:
            return True
        if flow_type in {"emission", "biosphere", "direct_emission", "elementary_flow"}:
            return True
        return "emission" in name and direction != "input"

    def _biosphere_omission_for_selected_method(self, record: Any, method: Any) -> dict[str, Any] | None:
        """Return an audit row for biosphere indicators outside the selected LCIA method.

        Some source inventories carry non-climate indicators such as land
        occupation area together with a carbon-footprint benchmark. Those rows
        should remain visible in audits, but they should not hard-block a GWP
        calculation when Brightway has no characterized elementary flow for the
        indicator.
        """

        if not self._is_climate_or_gwp_method(method):
            return None
        if not self._is_non_climate_land_indicator(record):
            return None

        meta = self._record_metadata(record)
        semantic_contract = meta.get("semantic_contract") if isinstance(meta.get("semantic_contract"), dict) else {}
        raw_row = meta.get("raw_row") if isinstance(meta.get("raw_row"), dict) else {}
        review_meta = self._extract_review_metadata(record)
        method_name = self._method_name(method)
        amount = float(getattr(record, "amount", 0.0))
        unit = getattr(record, "unit", None)
        return {
            "record_id": getattr(record, "record_id", None),
            "flow_name": getattr(record, "flow_name", None),
            "exchange_type": "biosphere_omitted",
            "reason": "biosphere_indicator_not_characterized_by_selected_method",
            "resolution_route": "method_aware_biosphere_indicator_omission",
            "method": method,
            "method_name": method_name,
            "method_scope": "climate_change_or_gwp",
            "omitted_indicator_name": getattr(record, "flow_name", None),
            "semantic_class": (
                semantic_contract.get("semantic_class")
                or meta.get("semantic_class")
                or getattr(record, "semantic_class", None)
            ),
            "raw_category": raw_row.get("category"),
            "flow_type": getattr(record, "flow_type", None),
            "direction": getattr(record, "direction", None),
            "original_amount": amount,
            "original_unit": unit,
            "stage": getattr(record, "stage", None),
            "calculation_effect": "omitted_from_foreground_lcia_exchange_zero_characterized_contribution",
            "human_review_required": False,
            **review_meta,
        }

    def _is_climate_or_gwp_method(self, method: Any) -> bool:
        text = " ".join(str(x) for x in method) if isinstance(method, (tuple, list)) else str(method)
        text = text.lower()
        return any(token in text for token in ("ipcc", "gwp", "global warming", "climate change", "carbon footprint"))

    def _is_non_climate_land_indicator(self, record: Any) -> bool:
        meta = self._record_metadata(record)
        semantic_contract = meta.get("semantic_contract") if isinstance(meta.get("semantic_contract"), dict) else {}
        semantic_profile = meta.get("semantic_profile") if isinstance(meta.get("semantic_profile"), dict) else {}
        raw_row = meta.get("raw_row") if isinstance(meta.get("raw_row"), dict) else {}
        name = str(getattr(record, "flow_name", "") or "").strip().lower()
        combined = " ".join(
            str(x or "")
            for x in (
                getattr(record, "flow_type", None),
                getattr(record, "unit", None),
                getattr(record, "direction", None),
                semantic_contract.get("semantic_class"),
                semantic_profile.get("secondary_family"),
                raw_row.get("category"),
                name,
            )
        ).lower()

        if self._looks_like_climate_emission_name(name):
            return False
        if any(token in combined for token in ("biosphere_land_occupation", "biosphere_land_transformation", "land_occupation", "land_transformation")):
            return True
        if "land use" in name and any(unit in combined for unit in ("m2", "square meter", "square metre", "hectare", "ha")):
            return True
        return False

    def _looks_like_climate_emission_name(self, name: str) -> bool:
        name = name.lower()
        return bool(
            re.search(r"\b(co2|ch4|n2o|sf6|cf4|c2f6)\b", name)
            or "carbon dioxide" in name
            or "methane" in name
            or "nitrous oxide" in name
            or "dinitrogen monoxide" in name
            or "tetrafluoromethane" in name
            or "hexafluoroethane" in name
            or "hydrofluorocarbon" in name
            or "perfluorocarbon" in name
            or re.search(r"\bhfc[- ]?\d", name)
            or re.search(r"\bpfc[- ]?\d", name)
        )

    # --------------------------
    # Fuel combustion carbon balance
    # --------------------------

    def _apply_fuel_combustion_carbon_balance(
        self,
        *,
        structured_lci: StructuredLCI,
        exchanges: list[dict[str, Any]],
        provider_hits: list[dict[str, Any]],
        provider_audit: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Audit and, only when needed, add missing fossil CO2 combustion emissions.

        Many source LCIs list a fuel market input separately from direct stack
        CO2. Ecoinvent "market for fuel" datasets usually represent fuel supply,
        not combustion in the foreground equipment. A generic baseline therefore
        needs a carbon-balance guard:

        - If an explicit fossil CO2 combustion emission is already present and
          chemically plausible for the fuel amount, keep it and do not add more.
        - If a fuel input is clearly for combustion/heating and no corresponding
          explicit CO2 emission exists, add a foreground fossil CO2 biosphere
          exchange using a transparent engineering factor.
        - If there is a mismatch, leave the modeled exchanges unchanged and
          flag it for review instead of silently tuning to a benchmark.
        """

        audit: dict[str, Any] = {
            "schema_version": "fuel_combustion_carbon_balance_audit_v1",
            "status": "ok",
            "policy": "add_missing_combustion_co2_only_when_clear_fuel_combustion_has_no_explicit_co2; do_not_double_count_explicit_emissions",
            "fuel_record_count": 0,
            "explicit_combustion_co2_record_count": 0,
            "added_combustion_co2_count": 0,
            "records": [],
            "explicit_combustion_co2_records": [],
            "warnings": [],
        }
        policy = self._fuel_combustion_carbon_balance_policy(structured_lci)
        audit["execution_policy"] = policy

        explicit_co2_hits = [
            hit for hit in provider_hits
            if self._is_fossil_co2_combustion_hit(hit)
        ]
        excluded_non_positive_co2_hits = [
            hit for hit in provider_hits
            if self._is_co2_biosphere_hit(hit) and not self._has_positive_contribution_amount(hit)
        ]
        audit["explicit_combustion_co2_record_count"] = len(explicit_co2_hits)
        audit["explicit_combustion_co2_records"] = [
            {
                "record_id": hit.get("record_id"),
                "flow_name": hit.get("flow_name"),
                "converted_amount_kg_co2": hit.get("converted_amount"),
                "stage": hit.get("stage"),
                "provider_name": hit.get("provider_name"),
            }
            for hit in explicit_co2_hits
        ]
        audit["excluded_non_positive_co2_records"] = [
            {
                "record_id": hit.get("record_id"),
                "flow_name": hit.get("flow_name"),
                "converted_amount_kg_co2": hit.get("converted_amount"),
                "stage": hit.get("stage"),
                "reason": "non_positive_co2_is_capture_or_credit_not_existing_combustion_emission",
            }
            for hit in excluded_non_positive_co2_hits
        ]

        fuel_entries: list[tuple[Any, dict[str, Any], float]] = []
        for record in structured_lci.records:
            fuel = self._fuel_combustion_profile_for_record(record)
            if fuel is None:
                continue
            expected_kg = self._expected_fuel_combustion_co2_kg(record, fuel)
            if expected_kg is None or expected_kg <= 0:
                continue
            fuel_entries.append((record, fuel, expected_kg))

        aggregate_explicit_co2_hits = [
            hit for hit in explicit_co2_hits
            if not self._is_fuel_specific_explicit_co2_hit(hit)
        ]
        source_forces_auto_add = (
            policy.get("policy_source") == "source_alignment_execution_policy_auto_add"
            and bool(policy.get("auto_add_missing_combustion_co2"))
        )
        suppress_auto_add_due_to_aggregate_explicit_co2 = bool(
            aggregate_explicit_co2_hits
            and len(fuel_entries) > 1
            and not source_forces_auto_add
        )
        if suppress_auto_add_due_to_aggregate_explicit_co2:
            audit["warnings"].append(
                "Aggregate explicit foreground CO2 emission is present with multiple fuel inputs; "
                "per-fuel auto-added combustion CO2 is suppressed to avoid double counting."
            )
        audit["aggregate_explicit_co2_policy"] = {
            "aggregate_explicit_co2_record_count": len(aggregate_explicit_co2_hits),
            "multiple_fuel_record_count": len(fuel_entries),
            "auto_add_suppressed": suppress_auto_add_due_to_aggregate_explicit_co2,
            "source_forces_auto_add": source_forces_auto_add,
            "aggregate_record_ids": [hit.get("record_id") for hit in aggregate_explicit_co2_hits],
        }

        unmatched_explicit = list(explicit_co2_hits)
        additions: list[dict[str, Any]] = []

        for record, fuel, expected_kg in fuel_entries:
            fuel_audit = {
                "record_id": getattr(record, "record_id", None),
                "flow_name": getattr(record, "flow_name", None),
                "stage": getattr(record, "stage", None),
                "fuel_family": fuel.get("fuel_family"),
                "combustion_role": fuel.get("combustion_role"),
                "expected_combustion_co2_kg": expected_kg,
                "expected_factor_kg_co2_per_source_unit": fuel.get("factor"),
                "factor_basis": fuel.get("basis"),
                "action": "audit_only",
                "match_status": "no_explicit_co2_match",
            }

            inclusive_provider = self._combustion_inclusive_energy_service_provider_for_record(
                record=record,
                provider_hits=provider_hits,
            )
            if inclusive_provider is not None:
                fuel_audit.update(
                    {
                        "match_status": "combustion_inclusive_heat_or_steam_provider",
                        "action": "no_added_emission_provider_heat_or_steam_service_preserved",
                        "provider_record_id": inclusive_provider.get("record_id"),
                        "provider_name": inclusive_provider.get("provider_name"),
                        "reference_product": inclusive_provider.get("reference_product"),
                        "provider_unit": inclusive_provider.get("provider_unit"),
                        "review_required": False,
                        "review_reason": (
                            "mapped_provider_represents_delivered_heat_or_steam_service; "
                            "ecoinvent provider already includes fuel combustion burden"
                        ),
                    }
                )
                audit["records"].append(fuel_audit)
                continue

            if suppress_auto_add_due_to_aggregate_explicit_co2:
                fuel_audit.update(
                    {
                        "match_status": "aggregate_explicit_co2_present",
                        "action": "no_added_emission_aggregate_explicit_co2_preserved",
                        "review_required": True,
                        "review_reason": "aggregate_explicit_co2_present_multiple_fuels_no_per_fuel_auto_add",
                        "aggregate_explicit_co2_record_ids": [hit.get("record_id") for hit in aggregate_explicit_co2_hits],
                    }
                )
                audit["records"].append(fuel_audit)
                continue

            match = self._pop_matching_explicit_co2_hit(
                record=record,
                expected_kg=expected_kg,
                candidates=unmatched_explicit,
            )
            if match is not None:
                actual = float(match.get("converted_amount") or 0.0)
                ratio = actual / expected_kg if expected_kg else None
                fuel_audit.update(
                    {
                        "match_status": "matched_explicit_combustion_co2",
                        "matched_record_id": match.get("record_id"),
                        "matched_flow_name": match.get("flow_name"),
                        "actual_combustion_co2_kg": actual,
                        "actual_to_expected_ratio": ratio,
                        "action": "no_added_emission_existing_explicit_co2_preserved",
                    }
                )
                if ratio is not None and not (0.75 <= ratio <= 1.25):
                    fuel_audit["review_required"] = True
                    fuel_audit["review_reason"] = "explicit_combustion_co2_amount_outside_stoichiometric_tolerance"
                    audit["warnings"].append(
                        f"{fuel_audit['record_id']} matched {match.get('record_id')} but CO2 ratio={ratio:.3g}."
                    )
                audit["records"].append(fuel_audit)
                continue

            if fuel.get("auto_add_allowed") and policy.get("auto_add_missing_combustion_co2"):
                add_hit = self._add_missing_fuel_combustion_co2(
                    record=record,
                    amount_kg=expected_kg,
                    fuel_audit=fuel_audit,
                    exchanges=exchanges,
                    provider_hits=provider_hits,
                    provider_audit=provider_audit,
                )
                additions.append(add_hit)
                fuel_audit.update(
                    {
                        "action": "added_missing_fossil_co2_biosphere_exchange",
                        "added_record_id": add_hit.get("record_id"),
                        "added_flow_name": add_hit.get("flow_name"),
                        "added_amount_kg_co2": add_hit.get("converted_amount"),
                    }
                )
            else:
                fuel_audit["review_required"] = True
                fuel_audit["review_reason"] = (
                    "source_alignment_policy_disables_auto_added_combustion_co2"
                    if not policy.get("auto_add_missing_combustion_co2")
                    else "fuel_like_record_not_clear_combustion_service"
                )
                fuel_audit["action"] = "review_only_no_added_emission"
            audit["records"].append(fuel_audit)

        if not suppress_auto_add_due_to_aggregate_explicit_co2:
            for hit in unmatched_explicit:
                audit["warnings"].append(
                    "Explicit combustion CO2 was not matched to a fuel input: "
                    f"{hit.get('record_id')} / {hit.get('flow_name')}"
                )

        audit["fuel_record_count"] = len(audit["records"])
        audit["added_combustion_co2_count"] = len(additions)
        if audit["warnings"]:
            audit["status"] = "ok_with_review_warnings"
        return audit

    def _combustion_inclusive_energy_service_provider_for_record(
        self,
        *,
        record: Any,
        provider_hits: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Return a matching heat/steam service provider that already includes combustion.

        Foreground fuel-supply inputs such as natural gas, diesel, or coal often
        need a separate foreground combustion CO2 exchange. Delivered heat or
        steam services are different: the provider is the combustion process
        itself, so adding another synthetic stack CO2 row would double count.
        """

        record_id = str(getattr(record, "record_id", "") or "").strip()
        if not record_id:
            return None
        for hit in provider_hits:
            if str(hit.get("record_id") or "").strip() != record_id:
                continue
            if str(hit.get("exchange_type") or "").strip().lower() != "technosphere":
                continue
            if self._provider_hit_is_combustion_inclusive_heat_or_steam_service(hit):
                return hit
        return None

    def _provider_hit_is_combustion_inclusive_heat_or_steam_service(
        self,
        hit: dict[str, Any],
    ) -> bool:
        name = str(hit.get("provider_name") or "").strip().lower()
        reference_product = str(hit.get("reference_product") or "").strip().lower()
        text = f"{name} {reference_product}"

        heat_or_steam_reference = (
            reference_product.startswith("heat")
            or reference_product.startswith("steam")
            or "heat, district or industrial" in reference_product
            or "steam, in chemical industry" in reference_product
        )
        heat_or_steam_activity = any(
            marker in name
            for marker in [
                "market for heat",
                "heat production",
                "market group for heat",
                "market for steam",
                "steam production",
                "steam generation",
                "heat and power co-generation",
                "heat and power cogeneration",
            ]
        )
        if not (heat_or_steam_reference or heat_or_steam_activity):
            return False

        # Guard against material names that merely contain "heat" as part of a
        # product phrase; delivered heat/steam services in ecoinvent are energy
        # services, not fuel supply markets.
        if "market for natural gas" in name and not heat_or_steam_reference:
            return False
        if "market for diesel" in name and not heat_or_steam_reference:
            return False
        if "market for hard coal" in name and not heat_or_steam_reference:
            return False

        return any(
            marker in text
            for marker in [
                "natural gas",
                "diesel",
                "fuel oil",
                "heavy fuel oil",
                "coal",
                "lignite",
                "coke",
                "biogas",
                "wood",
                "biomass",
                "district or industrial",
                "steam",
            ]
        )

    def _fuel_combustion_carbon_balance_policy(self, structured_lci: StructuredLCI) -> dict[str, Any]:
        metadata = getattr(structured_lci, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = {}
        source_alignment = metadata.get("source_alignment_audit")
        if not isinstance(source_alignment, dict):
            bundle_metadata = metadata.get("bundle_metadata") if isinstance(metadata.get("bundle_metadata"), dict) else {}
            source_alignment = bundle_metadata.get("source_alignment_audit") if isinstance(bundle_metadata.get("source_alignment_audit"), dict) else {}
        execution_policy = source_alignment.get("execution_policy") if isinstance(source_alignment, dict) and isinstance(source_alignment.get("execution_policy"), dict) else {}

        raw = None
        for key in [
            "auto_add_missing_combustion_co2",
            "fuel_combustion_auto_add",
            "fuel_combustion_carbon_balance",
        ]:
            if key in execution_policy:
                raw = execution_policy.get(key)
                break

        auto_add = True
        reason = "default_generic_fuel_combustion_carbon_balance"
        if isinstance(raw, bool):
            auto_add = raw
            reason = "source_alignment_execution_policy_boolean"
        elif raw is not None:
            text = str(raw).strip().lower()
            if any(marker in text for marker in ["false", "no_auto_add", "do_not_add", "disabled", "review_only", "audit_only", "source_reported_only"]):
                auto_add = False
                reason = "source_alignment_execution_policy_review_only"
            elif any(marker in text for marker in ["true", "auto_add", "enabled"]):
                auto_add = True
                reason = "source_alignment_execution_policy_auto_add"

        return {
            "schema_version": "fuel_combustion_carbon_balance_execution_policy_v1",
            "auto_add_missing_combustion_co2": bool(auto_add),
            "policy_source": reason,
            "raw_policy_value": raw,
        }

    def _fuel_combustion_profile_for_record(self, record: Any) -> dict[str, Any] | None:
        flow_type = str(getattr(record, "flow_type", "") or "").lower()
        direction = str(getattr(record, "direction", "") or "").lower()
        name = str(getattr(record, "flow_name", "") or "").lower()
        category = str(self._record_metadata(record).get("category") or "").lower()
        raw = self._record_metadata(record).get("raw_row")
        if isinstance(raw, dict) and raw.get("category"):
            category = str(raw.get("category") or "").lower()

        text = " ".join([name, flow_type, category])
        if direction and direction not in {"input", "technosphere_input"}:
            return None
        if any(token in text for token in ["electricity", "steam", "water", "co2", "carbon dioxide"]):
            return None
        if any(
            token in text
            for token in [
                "material_feedstock",
                "feedstock_input",
                "raw_material",
                "raw material",
                "non_combustion",
                "non-combustion",
                "product_output",
            ]
        ):
            return None

        combustion_role = any(
            token in text
            for token in [
                "fuel",
                "heating",
                "burning",
                "combustion",
                "boiler",
                "dryer",
                "drying",
                "furnace",
                "heater",
                "kiln",
                "process_energy",
                "process energy",
                "process heat",
                "reformer",
                "thermal",
            ]
        )
        if not combustion_role:
            return None

        # Factors are per source mass unit where possible. They are engineering
        # carbon-balance defaults used only when explicit foreground combustion
        # CO2 is absent, not database provider evidence.
        if "natural gas" in text or re.search(r"\bng\b", text):
            return {
                "fuel_family": "natural_gas",
                "combustion_role": "foreground_fuel_combustion",
                "factor": 2.75,
                "factor_unit": "kg CO2/kg natural gas",
                "energy_factor": 0.0561,
                "energy_factor_unit": "kg CO2/MJ natural gas",
                "volume_factors": {"m3": 2.008, "ft3": 0.0569},
                "volume_factor_unit": "kg CO2 per m3 or ft3 natural gas",
                "basis": "stoichiometric methane-rich natural gas combustion default; 1 kg CH4 -> 2.75 kg CO2; volume factor uses 35.8 MJ/m3 and 0.0561 kg CO2/MJ",
                "auto_add_allowed": True,
            }
        if "diesel" in text:
            return {
                "fuel_family": "diesel",
                "combustion_role": "foreground_fuel_combustion",
                "factor": 3.16,
                "factor_unit": "kg CO2/kg diesel",
                "energy_factor": 0.0741,
                "energy_factor_unit": "kg CO2/MJ diesel",
                "volume_factors": {"l": 2.65, "liter": 2.65, "gallon": 10.03, "gal": 10.03},
                "volume_factor_unit": "kg CO2 per L or US gal diesel",
                "basis": "generic diesel combustion carbon-balance default; volume factor uses representative diesel density and carbon oxidation",
                "auto_add_allowed": True,
            }
        if "gasoline" in text or "petrol" in text:
            return {
                "fuel_family": "gasoline",
                "combustion_role": "foreground_fuel_combustion",
                "factor": 3.07,
                "factor_unit": "kg CO2/kg gasoline",
                "energy_factor": 0.0693,
                "energy_factor_unit": "kg CO2/MJ gasoline",
                "volume_factors": {"l": 2.31, "liter": 2.31, "gallon": 8.74, "gal": 8.74},
                "volume_factor_unit": "kg CO2 per L or US gal gasoline",
                "basis": "generic gasoline combustion carbon-balance default; volume factor uses representative gasoline density and carbon oxidation",
                "auto_add_allowed": True,
            }
        if "lpg" in text or "liquefied petroleum gas" in text or "propane" in text:
            return {
                "fuel_family": "lpg",
                "combustion_role": "foreground_fuel_combustion",
                "factor": 3.0,
                "factor_unit": "kg CO2/kg LPG",
                "energy_factor": 0.0631,
                "energy_factor_unit": "kg CO2/MJ LPG",
                "volume_factors": {"l": 1.62, "liter": 1.62, "gallon": 6.13, "gal": 6.13},
                "volume_factor_unit": "kg CO2 per L or US gal LPG/propane",
                "basis": "generic LPG combustion carbon-balance default; volume factor uses representative LPG density and carbon oxidation",
                "auto_add_allowed": True,
            }
        if "fuel oil" in text or "residual oil" in text or "heavy oil" in text:
            return {
                "fuel_family": "fuel_oil",
                "combustion_role": "foreground_fuel_combustion",
                "factor": 3.11,
                "factor_unit": "kg CO2/kg fuel oil",
                "energy_factor": 0.0774,
                "energy_factor_unit": "kg CO2/MJ fuel oil",
                "basis": "generic fuel-oil combustion carbon-balance default",
                "auto_add_allowed": True,
            }
        if "coal" in text or "coke" in text or "anthracite" in text or "lignite" in text:
            return {
                "fuel_family": "solid_fossil_fuel",
                "combustion_role": "foreground_fuel_combustion",
                "factor": 3.0,
                "factor_unit": "kg CO2/kg fossil solid fuel",
                "energy_factor": 0.0946,
                "energy_factor_unit": "kg CO2/MJ fossil solid fuel",
                "basis": "generic solid fossil fuel carbon-balance screening default; requires review",
                "auto_add_allowed": True,
            }
        return None

    def _expected_fuel_combustion_co2_kg(self, record: Any, fuel: dict[str, Any]) -> float | None:
        amount = float(getattr(record, "amount", 0.0))
        unit = self._normalize_unit(getattr(record, "unit", None))
        factor = float(fuel.get("factor") or 0.0)
        if factor <= 0:
            return None
        if unit in {"kg", "kilogram"}:
            return amount * factor
        if unit in {"t", "ton", "tonne"}:
            return amount * 1000.0 * factor
        energy_factor = float(fuel.get("energy_factor") or 0.0)
        if energy_factor > 0:
            if unit in {"mj", "megajoule"}:
                return amount * energy_factor
            if unit in {"kj", "kilojoule"}:
                return amount * 0.001 * energy_factor
            if unit in {"gj", "gigajoule"}:
                return amount * 1000.0 * energy_factor
            if unit in {"kwh", "kilowatt hour", "kilowatt-hour"}:
                return amount * 3.6 * energy_factor
        volume_factors = fuel.get("volume_factors")
        if isinstance(volume_factors, dict):
            if unit in {"m3", "cubic meter", "cubic metre"} and volume_factors.get("m3"):
                return amount * float(volume_factors["m3"])
            if unit in {"ft3", "cubic foot", "cubic feet"} and volume_factors.get("ft3"):
                return amount * float(volume_factors["ft3"])
            if unit in {"l", "liter", "litre"} and (volume_factors.get("l") or volume_factors.get("liter")):
                return amount * float(volume_factors.get("l") or volume_factors.get("liter"))
            if unit in {"gallon", "gal", "us gallon", "us gal"} and (volume_factors.get("gallon") or volume_factors.get("gal")):
                return amount * float(volume_factors.get("gallon") or volume_factors.get("gal"))
        # Avoid silent density/LHV assumptions beyond explicitly encoded common
        # foreground fuel volume factors.
        return None

    def _is_fossil_co2_combustion_hit(self, hit: dict[str, Any]) -> bool:
        if not self._has_positive_contribution_amount(hit):
            return False
        if hit.get("exchange_type") != "biosphere":
            return False
        name = " ".join(
            str(hit.get(k) or "").lower()
            for k in ["flow_name", "provider_name", "biosphere_name"]
        )
        if "carbon dioxide" not in name and "co2" not in name and "co₂" not in name:
            return False
        if "combust" in name or "burn" in name or "flue" in name or "fuel" in name or "natural gas" in name:
            return True
        raw_name = str(hit.get("flow_name") or "").lower()
        return "carbon dioxide" in raw_name or "co2" in raw_name or "co₂" in raw_name

    def _has_positive_contribution_amount(self, hit: dict[str, Any]) -> bool:
        try:
            return float(hit.get("converted_amount") or 0.0) > 0.0
        except (TypeError, ValueError):
            return False

    def _is_co2_biosphere_hit(self, hit: dict[str, Any]) -> bool:
        if hit.get("exchange_type") != "biosphere":
            return False
        name = " ".join(
            str(hit.get(k) or "").lower()
            for k in ["flow_name", "provider_name", "biosphere_name"]
        )
        return "carbon dioxide" in name or "co2" in name or "co₂" in name

    def _is_fuel_specific_explicit_co2_hit(self, hit: dict[str, Any]) -> bool:
        name = " ".join(
            str(hit.get(k) or "").lower()
            for k in ["flow_name", "provider_name", "biosphere_name"]
        )
        if not ("carbon dioxide" in name or "co2" in name or "co₂" in name):
            return False
        return any(
            token in name
            for token in [
                "natural gas",
                "diesel",
                "fuel oil",
                "coal",
                "anthracite",
                "coke",
                "lignite",
                "combustion of",
                "burning of",
                "from natural gas",
                "from diesel",
                "from coal",
                "from anthracite",
                "from coke",
            ]
        )

    def _pop_matching_explicit_co2_hit(
        self,
        *,
        record: Any,
        expected_kg: float,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not candidates:
            return None
        record_stage = str(getattr(record, "stage", "") or "").strip().lower()
        record_name = str(getattr(record, "flow_name", "") or "").strip().lower()
        best_idx = None
        best_score = None
        for idx, hit in enumerate(candidates):
            actual = float(hit.get("converted_amount") or 0.0)
            if actual <= 0:
                continue
            ratio = actual / expected_kg if expected_kg else 0.0
            if not (0.5 <= ratio <= 1.75):
                continue
            hit_stage = str(hit.get("stage") or "").strip().lower()
            hit_name = str(hit.get("flow_name") or "").strip().lower()
            score = abs(1.0 - ratio)
            if record_stage and hit_stage and record_stage == hit_stage:
                score -= 0.2
            if any(token in hit_name for token in ["combust", "burn", "natural gas"]) and any(
                token in record_name for token in ["natural gas", "fuel", "heating", "burn"]
            ):
                score -= 0.2
            if best_score is None or score < best_score:
                best_score = score
                best_idx = idx
        if best_idx is None:
            return None
        return candidates.pop(best_idx)

    def _add_missing_fuel_combustion_co2(
        self,
        *,
        record: Any,
        amount_kg: float,
        fuel_audit: dict[str, Any],
        exchanges: list[dict[str, Any]],
        provider_hits: list[dict[str, Any]],
        provider_audit: list[dict[str, Any]],
    ) -> dict[str, Any]:
        source_record_id = str(getattr(record, "record_id", "") or "fuel")
        flow_name = f"Combustion CO2 from {getattr(record, 'flow_name', 'fuel')}"
        synthetic_record_id = f"{source_record_id}_combustion_co2"
        biosphere_record = LCIRecord(
            record_id=synthetic_record_id,
            stage=getattr(record, "stage", None),
            flow_name="Carbon dioxide, fossil",
            flow_type="biosphere",
            direction="output",
            amount=float(amount_kg),
            unit="kilogram",
            process_name=getattr(record, "process_name", None),
            metadata={"selection_source": "fuel_combustion_carbon_balance"},
        )
        mapped = self.biosphere_mapper.map_record(biosphere_record)
        biosphere_key = mapped.key or FOSSIL_CO2_FALLBACK_BIOSPHERE_KEY
        biosphere_name = mapped.name or "Carbon dioxide, fossil"
        biosphere_categories = tuple(mapped.categories or ("air",))
        biosphere_unit = mapped.unit or "kilogram"
        biosphere_mapping_audit = mapped.audit or {
            "status": "fallback",
            "reason": mapped.reason or "biosphere_mapper_failed_for_auto_added_combustion_co2",
            "fallback_key": FOSSIL_CO2_FALLBACK_BIOSPHERE_KEY,
        }
        exchange = {
            "input": biosphere_key,
            "amount": float(amount_kg),
            "type": "biosphere",
            "name": biosphere_name,
            "unit": biosphere_unit,
            "comment": "Auto-added by generic fuel combustion carbon-balance audit because no explicit foreground combustion CO2 emission was present.",
            "record_id": synthetic_record_id,
            "stage": getattr(record, "stage", None),
            "original_unit": getattr(record, "unit", None),
            "biosphere_selection_source": "fuel_combustion_carbon_balance",
            "biosphere_mapping_audit": biosphere_mapping_audit,
        }
        exchanges.append(exchange)

        audit = {
            "record_id": synthetic_record_id,
            "source_record_id": source_record_id,
            "flow_name": flow_name,
            "exchange_type": "biosphere",
            "actual_biosphere_key": biosphere_key,
            "actual_biosphere_name": biosphere_name,
            "actual_biosphere_categories": biosphere_categories,
            "actual_unit": biosphere_unit,
            "resolution_route": "fuel_combustion_carbon_balance_auto_add",
            "biosphere_mapping_audit": biosphere_mapping_audit,
            "fuel_combustion_audit": dict(fuel_audit),
        }
        provider_audit.append(audit)

        hit = {
            "record_id": synthetic_record_id,
            "source_record_id": source_record_id,
            "flow_name": flow_name,
            "exchange_type": "biosphere",
            "biosphere_name": biosphere_name,
            "biosphere_key": biosphere_key,
            "biosphere_categories": biosphere_categories,
            "provider_name": biosphere_name,
            "provider_key": biosphere_key,
            "provider_unit": biosphere_unit,
            "reference_product": None,
            "location": None,
            "converted_amount": float(amount_kg),
            "original_amount": float(getattr(record, "amount", 0.0)),
            "original_unit": getattr(record, "unit", None),
            "stage": getattr(record, "stage", None),
            "mapped_candidate_id": None,
            "provider_resolution_route": "fuel_combustion_carbon_balance_auto_add",
            "provider_id_consistent": True,
            "biosphere_mapping_audit": biosphere_mapping_audit,
            "fuel_combustion_audit": dict(fuel_audit),
        }
        provider_hits.append(hit)
        return hit

    # --------------------------
    # Metadata abstraction and strict provider lookup
    # --------------------------

    def _extract_resolution_view(self, record: Any) -> dict[str, Any]:
        meta = dict(getattr(record, "metadata", {}) or {})

        strategy_name = meta.get("strategy_name")
        strategy_hints = dict(meta.get("strategy_hints") or {})
        resolution_candidates = list(meta.get("resolution_candidates") or [])

        mapped_dataset = meta.get("mapped_dataset")
        mapped_candidate_id = meta.get("mapped_candidate_id")
        provider_resolution_status = meta.get("provider_resolution_status")
        resolution_decision = meta.get("resolution_decision")
        review_state = meta.get("review_state")
        mapping_path = meta.get("mapping_path")
        review_packet = dict(meta.get("review_packet") or {})
        llm_reviewer_result = dict(meta.get("llm_reviewer_result") or {})
        reviewer_final_reasons = list(meta.get("reviewer_final_reasons") or [])
        needs_attention = bool(meta.get("needs_attention", False))
        attention_reason = meta.get("attention_reason")
        risk_level = meta.get("risk_level")
        manual_review_reason = meta.get("manual_review_reason")
        geography_audit = dict(meta.get("geography_audit") or {})
        requested_location = meta.get("requested_location") or geography_audit.get("requested_location")
        selected_location = meta.get("selected_location") or geography_audit.get("selected_location")
        location_match_type = meta.get("location_match_type") or geography_audit.get("location_match_type")
        geography_resolution = meta.get("geography_resolution") or geography_audit.get("geography_resolution")
        location_fallback_order = meta.get("location_fallback_order") or geography_audit.get("location_fallback_order")
        candidate_locations_seen = meta.get("candidate_locations_seen") or geography_audit.get("candidate_locations_seen")
        geography_warning = meta.get("geography_warning") or geography_audit.get("geography_warning")

        legacy = dict(meta.get("resolution_result") or {})
        legacy_selected = dict(legacy.get("selected_candidate") or {})

        if not mapped_dataset:
            mapped_dataset = legacy_selected.get("candidate_name")
        if not mapped_candidate_id:
            mapped_candidate_id = legacy_selected.get("candidate_id") or legacy_selected.get("provider_id")
        if not provider_resolution_status:
            provider_resolution_status = (
                legacy_selected.get("provider_resolution_status")
                or legacy.get("provider_resolution_status")
            )
        if not resolution_decision:
            resolution_decision = legacy.get("decision")
        if not review_state:
            review_state = legacy.get("review_state") or review_packet.get("review_state")
        if not mapping_path:
            mapping_path = legacy.get("mapping_path") or review_packet.get("mapping_path")
        if not llm_reviewer_result and review_packet.get("llm_reviewer_result"):
            llm_reviewer_result = dict(review_packet.get("llm_reviewer_result") or {})
        if not reviewer_final_reasons and review_packet.get("reviewer_final_reasons"):
            reviewer_final_reasons = list(review_packet.get("reviewer_final_reasons") or [])
        if not resolution_candidates:
            resolution_candidates = list(legacy.get("candidates") or [])

        candidate_name = str(mapped_dataset or "").strip()
        candidate_name_head = candidate_name.split("|")[0].strip() if candidate_name else ""

        reference_product = None
        location = None
        reference_unit = None

        if legacy_selected:
            reference_product = legacy_selected.get("reference_product_name")
            location = legacy_selected.get("location")
            reference_unit = legacy_selected.get("reference_unit")

        if not reference_product:
            for cand in resolution_candidates:
                cand_name = str(cand.get("candidate_name") or "").strip()
                cand_id = str(cand.get("candidate_id") or cand.get("provider_id") or "").strip()
                if (candidate_name and cand_name == candidate_name) or (
                    mapped_candidate_id and cand_id == str(mapped_candidate_id)
                ):
                    reference_product = cand.get("reference_product_name")
                    location = location or cand.get("location")
                    reference_unit = reference_unit or cand.get("reference_unit")
                    break

        return {
            "raw_flow_name": getattr(record, "flow_name", None),
            "strategy_name": strategy_name,
            "strategy_hints": strategy_hints,
            "mapped_dataset": mapped_dataset,
            "candidate_name_head": candidate_name_head,
            "mapped_candidate_id": str(mapped_candidate_id).strip() if mapped_candidate_id else None,
            "provider_resolution_status": provider_resolution_status,
            "reference_product_name": reference_product,
            "reference_unit": reference_unit,
            "location": location,
            "resolution_candidates": resolution_candidates,
            "legacy_resolution_result": legacy,
            "resolution_decision": resolution_decision,
            "review_state": review_state,
            "mapping_path": mapping_path,
            "review_packet": review_packet,
            "llm_reviewer_result": llm_reviewer_result,
            "reviewer_final_reasons": reviewer_final_reasons,
            "needs_attention": needs_attention,
            "attention_reason": attention_reason,
            "risk_level": risk_level,
            "manual_review_reason": manual_review_reason,
            "geography_audit": geography_audit,
            "requested_location": requested_location,
            "selected_location": selected_location,
            "location_match_type": location_match_type,
            "geography_resolution": geography_resolution,
            "location_fallback_order": location_fallback_order,
            "candidate_locations_seen": candidate_locations_seen,
            "geography_warning": geography_warning,
        }


    def _extract_review_metadata(self, record: Any) -> dict[str, Any]:
        """Return audit-safe reviewer/closure metadata for a structured LCI record."""
        view = self._extract_resolution_view(record)
        reviewer = dict(view.get("llm_reviewer_result") or {})
        out = {
            "resolution_decision": view.get("resolution_decision"),
            "review_state": view.get("review_state"),
            "mapping_path": view.get("mapping_path"),
            "needs_attention": view.get("needs_attention"),
            "attention_reason": view.get("attention_reason"),
            "risk_level": view.get("risk_level"),
            "manual_review_reason": view.get("manual_review_reason"),
            "llm_reviewer_decision": reviewer.get("decision"),
            "llm_reviewer_match_type": reviewer.get("match_type"),
            "llm_reviewer_confidence": reviewer.get("confidence"),
            "llm_reviewer_used": reviewer.get("used_llm"),
            "llm_reviewer_required_human_check": reviewer.get("required_human_check"),
            "reviewer_final_reasons": list(view.get("reviewer_final_reasons") or []),
            "requested_location": view.get("requested_location"),
            "selected_location": view.get("selected_location"),
            "location_match_type": view.get("location_match_type"),
            "geography_resolution": view.get("geography_resolution"),
            "location_fallback_order": view.get("location_fallback_order"),
            "candidate_locations_seen": view.get("candidate_locations_seen"),
            "geography_warning": view.get("geography_warning"),
        }
        meta = self._record_metadata(record)
        if isinstance(meta.get("conversion_gap_resolution"), dict):
            out["conversion_gap_resolution"] = meta.get("conversion_gap_resolution")
        if meta.get("conversion_assumption_required"):
            out["conversion_assumption_required"] = True
        if meta.get("result_grade_effect"):
            out["result_grade_effect"] = meta.get("result_grade_effect")
        return {k: v for k, v in out.items() if v is not None}

    def _dataset_to_provider(
        self,
        ds: Any,
        *,
        resolution_route: str,
        expected_candidate_id: str | None,
        audit: dict[str, Any] | None = None,
    ) -> ResolvedProvider:
        return ResolvedProvider(
            key=ds.key,
            database=ds.key[0],
            code=ds.key[1],
            name=str(ds.get("name") or ""),
            reference_product=str(
                ds.get("reference product")
                or ds.get("reference_product")
                or ""
            ) or None,
            location=str(ds.get("location") or "") or None,
            unit=str(ds.get("unit") or "") or None,
            resolution_route=resolution_route,
            expected_candidate_id=expected_candidate_id,
            provider_audit=dict(audit or {}),
        )

    def _resolve_provider_by_candidate_id(
        self,
        bg_db: bd.Database,
        *,
        candidate_id: str,
        view: dict[str, Any],
    ) -> ResolvedProvider | None:
        code = str(candidate_id or "").strip()
        if not code:
            return None

        key = (self.background_db_name, code)
        try:
            ds = bd.get_activity(key)
        except Exception:
            ds = None

        if ds is None:
            # Some Brightway installations expose Database.get; keep as secondary exact-code path.
            try:
                ds = bg_db.get(code)
            except Exception:
                ds = None

        if ds is None:
            audit = {
                "mapped_candidate_id": code,
                "mapped_dataset": view.get("mapped_dataset"),
                "provider_lookup_status": "mapped_candidate_id_not_found",
            }
            if self.strict_provider_id_match:
                raise RuntimeError(
                    "Mapped Brightway candidate_id was not found in the configured background database. "
                    f"record={view.get('raw_flow_name')!r}, candidate_id={code!r}, "
                    f"database={self.background_db_name!r}. This is a hard failure because "
                    "strict_provider_id_match=True. Re-run mapping against the same BW2 database "
                    "or disable strict_provider_id_match only for debugging."
                )
            return None

        audit = {
            "mapped_candidate_id": code,
            "mapped_dataset": view.get("mapped_dataset"),
            "provider_lookup_status": "exact_candidate_id_match",
        }
        return self._dataset_to_provider(
            ds,
            resolution_route="exact_mapped_candidate_id",
            expected_candidate_id=code,
            audit=audit,
        )

    def _resolve_provider_from_record(
        self, record: Any, bg_db: bd.Database
    ) -> ResolvedProvider | None:
        view = self._extract_resolution_view(record)

        mapped_candidate_id = view.get("mapped_candidate_id")
        if mapped_candidate_id:
            exact_by_id = self._resolve_provider_by_candidate_id(
                bg_db,
                candidate_id=mapped_candidate_id,
                view=view,
            )
            if exact_by_id is not None:
                return exact_by_id

        if self.strict_provider_id_match and mapped_candidate_id:
            raise RuntimeError(
                f"Strict provider lookup failed for {getattr(record, 'record_id', None)} / "
                f"{getattr(record, 'flow_name', None)} with mapped_candidate_id={mapped_candidate_id}."
            )

        candidate_name = str(view.get("candidate_name_head") or "").strip()
        ref_product = str(view.get("reference_product_name") or "").strip() or None
        location = str(view.get("location") or "").strip() or None
        strategy_name = str(view.get("strategy_name") or "")
        strategy_hints = dict(view.get("strategy_hints") or {})

        # Fallback route: only used for historical bundles without exact BW2 code.
        exact = self._find_dataset(
            bg_db,
            name=candidate_name or None,
            reference_product=ref_product,
            location=location,
            strategy_name=strategy_name,
            strategy_hints=strategy_hints,
            raw_flow_name=str(getattr(record, "flow_name", "") or ""),
        )
        if exact is not None:
            exact.resolution_route = "fallback_name_ref_location"
            exact.expected_candidate_id = mapped_candidate_id
            exact.provider_audit = {
                "mapped_candidate_id": mapped_candidate_id,
                "mapped_dataset": view.get("mapped_dataset"),
                "provider_lookup_status": "fallback_name_ref_location",
            }
            return exact

        if ref_product:
            for loc in [location, None]:
                by_ref = self._find_dataset(
                    bg_db,
                    name=None,
                    reference_product=ref_product,
                    location=loc,
                    strategy_name=strategy_name,
                    strategy_hints=strategy_hints,
                    raw_flow_name=str(getattr(record, "flow_name", "") or ""),
                )
                if by_ref is not None:
                    by_ref.resolution_route = "fallback_reference_product"
                    by_ref.expected_candidate_id = mapped_candidate_id
                    by_ref.provider_audit = {
                        "mapped_candidate_id": mapped_candidate_id,
                        "mapped_dataset": view.get("mapped_dataset"),
                        "provider_lookup_status": "fallback_reference_product",
                    }
                    return by_ref

        if candidate_name:
            by_name = self._find_dataset(
                bg_db,
                name=candidate_name,
                reference_product=None,
                location=None,
                strategy_name=strategy_name,
                strategy_hints=strategy_hints,
                raw_flow_name=str(getattr(record, "flow_name", "") or ""),
            )
            if by_name is not None:
                by_name.resolution_route = "fallback_candidate_name"
                by_name.expected_candidate_id = mapped_candidate_id
                by_name.provider_audit = {
                    "mapped_candidate_id": mapped_candidate_id,
                    "mapped_dataset": view.get("mapped_dataset"),
                    "provider_lookup_status": "fallback_candidate_name",
                }
                return by_name

        for cand in list(view.get("resolution_candidates") or []):
            cand_id = str(cand.get("candidate_id") or cand.get("provider_id") or "").strip()
            if cand_id:
                found = self._resolve_provider_by_candidate_id(bg_db, candidate_id=cand_id, view=view)
                if found is not None:
                    found.resolution_route = "fallback_candidate_list_exact_id"
                    return found

        return None

    def _find_dataset(
        self,
        db: bd.Database,
        *,
        name: str | None,
        reference_product: str | None,
        location: str | None,
        strategy_name: str | None,
        strategy_hints: dict[str, Any] | None,
        raw_flow_name: str | None,
    ) -> ResolvedProvider | None:
        name_l = (name or "").strip().lower()
        ref_l = (reference_product or "").strip().lower()
        loc_l = (location or "").strip().lower()
        flow_l = str(raw_flow_name or "").strip().lower()

        hints = dict(strategy_hints or {})
        preferred_patterns = [
            str(x).strip().lower()
            for x in (hints.get("preferred_candidate_patterns") or [])
            if str(x).strip()
        ]
        forbidden_patterns = [
            str(x).strip().lower()
            for x in (hints.get("forbidden_candidate_patterns") or [])
            if str(x).strip()
        ]
        require_market_dataset = bool(hints.get("require_market_dataset"))

        matches: list[Any] = []
        for ds in db:
            ds_name = str(ds.get("name") or "").strip().lower()
            ds_ref = str(
                ds.get("reference product") or ds.get("reference_product") or ""
            ).strip().lower()
            ds_loc = str(ds.get("location") or "").strip().lower()

            if name_l and ds_name != name_l:
                continue
            if ref_l and ds_ref != ref_l:
                continue
            if loc_l and ds_loc != loc_l:
                continue
            if forbidden_patterns and any(pat in ds_name or pat in ds_ref for pat in forbidden_patterns):
                continue
            matches.append(ds)

        if not matches:
            return None

        preferred = self._prefer_dataset(
            matches=matches,
            require_market_dataset=require_market_dataset,
            preferred_patterns=preferred_patterns,
            flow_name=flow_l,
            strategy_name=str(strategy_name or ""),
        )
        return self._dataset_to_provider(
            preferred,
            resolution_route="fallback_dataset_search",
            expected_candidate_id=None,
        )

    def _prefer_dataset(
        self,
        *,
        matches: list[Any],
        require_market_dataset: bool,
        preferred_patterns: list[str],
        flow_name: str,
        strategy_name: str,
    ) -> Any:
        broad_order = {
            "glo": 0,
            "global": 0,
            "row": 1,
            "rest-of-world": 1,
            "rest of world": 1,
        }

        def score(ds: Any):
            ds_name = str(ds.get("name") or "").strip().lower()
            ds_ref = str(
                ds.get("reference product") or ds.get("reference_product") or ""
            ).strip().lower()
            ds_loc = str(ds.get("location") or "").strip().lower()

            market_bonus = 0
            if require_market_dataset and ("market for" in ds_name or "market group for" in ds_name):
                market_bonus = -20
            elif require_market_dataset:
                market_bonus = 20

            preferred_bonus = 0
            if preferred_patterns and any(p in ds_name or p in ds_ref for p in preferred_patterns):
                preferred_bonus = -10

            geography_score = broad_order.get(ds_loc, 5)
            return (market_bonus + preferred_bonus + geography_score, ds_name, ds_ref)

        return sorted(matches, key=score)[0]

    # N69A_BACKEND_USES_CORE_UNIT_REGISTRY_V1
    def _normalize_unit(self, unit: str | None) -> str:
        """Canonicalize units using src.core.unit_registry.

        Brightway backend must not maintain a second local alias table. The
        normalization/conversion resolver and BW2 backend now share the same
        canonical unit source.
        """
        return canonical_unit(unit)


    def _conversion_validation_passes(self, value: Any) -> bool:
        """Accept validation labels emitted by conversion_gap_resolver.

        Examples:
          pass
          pass_via_llm_candidate_rule_validation
          validated

        Empty validation is treated as neutral because some deterministic
        same-unit bridges do not carry detailed validation fields.
        """
        v = str(value or "").strip().lower()
        if not v:
            return True
        return (
            v in {"pass", "ok", "validated"}
            or v.startswith("pass_")
            or v.startswith("pass-")
        )



    # N66_BACKEND_CONSUMES_RESOLVED_CONVERSION_GAPS_V1
    def _conversion_gap_bridge_for_record(
        self,
        record: Any,
        *,
        source_unit: str | None = None,
        provider_unit: str | None = None,
    ) -> dict[str, Any] | None:
        """Use conversion-gap resolver outputs in the BW2 backend.

        Step 10b may resolve unit alignment deterministically or via an
        explicit assumption. The backend must consume those validated gaps
        instead of only accepting LLM-imputed assumptions. This keeps unit
        conversion governed by the upstream conversion contract.
        """
        meta = self._record_metadata(record)
        conv = meta.get("conversion_gap_resolution") if isinstance(meta.get("conversion_gap_resolution"), dict) else {}
        gaps = conv.get("gaps") or [] if isinstance(conv, dict) else []

        expected_src = self._normalize_unit(source_unit)
        expected_dst = self._normalize_unit(provider_unit)

        for gap in gaps:
            if not isinstance(gap, dict):
                continue

            status = str(gap.get("status") or "").strip()
            status_l = status.lower()
            if not status_l.startswith("resolved_"):
                continue

            gap_src = self._normalize_unit(gap.get("from_unit"))
            gap_dst = self._normalize_unit(gap.get("to_unit"))

            if expected_src and gap_src and gap_src != expected_src:
                continue
            if expected_dst and gap_dst and gap_dst != expected_dst:
                continue

            validation = gap.get("validation") if isinstance(gap.get("validation"), dict) else {}
            dim = str(validation.get("dimension_check") or "").strip().lower()
            direction = str(validation.get("direction_check") or "").strip().lower()

            if not self._conversion_validation_passes(dim):
                continue
            if not self._conversion_validation_passes(direction):
                continue

            cand = gap.get("candidate_parameter") if isinstance(gap.get("candidate_parameter"), dict) else {}
            factor = cand.get("factor")
            try:
                factor = float(factor)
            except Exception:
                continue

            if factor <= 0:
                continue

            return {
                "profile_id": cand.get("profile_id") or gap.get("gap_id") or f"conversion_gap_{gap.get('record_id')}",
                "factor": factor,
                "description": cand.get("description") or gap.get("relation_type") or "Resolved conversion-gap unit bridge.",
                "status": status,
                "action": gap.get("action"),
                "from_unit": gap.get("from_unit"),
                "to_unit": gap.get("to_unit"),
            }

        return None

    def _convert_amount_for_provider(
        self, record: Any, provider: ResolvedProvider
    ) -> tuple[float, str | None]:
        amount = float(getattr(record, "amount", 0.0))
        src_unit_raw = str(getattr(record, "unit", "") or "")
        dst_unit_raw = str(provider.unit or "")
        src_unit = self._normalize_unit(src_unit_raw)
        dst_unit = self._normalize_unit(dst_unit_raw)
        flow_name = str(getattr(record, "flow_name", "") or "")

        if not src_unit or not dst_unit or src_unit == dst_unit:
            return amount, None

        # N69A_BACKEND_USES_CORE_UNIT_REGISTRY_V1
        # Same-dimension deterministic conversions must come from the central
        # unit registry, not from backend-local hard-coded cases.
        factor = deterministic_unit_factor(src_unit_raw, dst_unit_raw)
        if factor is not None:
            converted = amount * float(factor)
            if converted == amount:
                return amount, (
                    f"Applied central unit-registry alias/identity bridge for '{flow_name}': "
                    f"{amount} {src_unit_raw} -> {converted} {dst_unit_raw}."
                )
            return converted, (
                f"Applied central unit-registry deterministic conversion for '{flow_name}': "
                f"{amount} {src_unit_raw} -> {converted} {dst_unit_raw}; factor={factor}."
            )


        # N66_BACKEND_CONSUMES_RESOLVED_CONVERSION_GAPS_V1
        conversion_gap_bridge = self._conversion_gap_bridge_for_record(
            record,
            source_unit=src_unit,
            provider_unit=dst_unit,
        )
        if conversion_gap_bridge:
            factor = float(conversion_gap_bridge.get("factor"))
            converted = amount * factor
            review_note = " requires_review" if conversion_gap_bridge.get("status") == "resolved_llm_imputed_assumption" else ""
            return converted, (
                f"Applied resolved conversion-gap bridge {conversion_gap_bridge.get('profile_id')} "
                f"for '{flow_name}': {amount} {src_unit_raw} -> {converted} {dst_unit_raw}. "
                f"status={conversion_gap_bridge.get('status')}; "
                f"{conversion_gap_bridge.get('description', '')}{review_note}"
            )

        bridge = find_unit_bridge(flow_name=flow_name, from_unit=src_unit, to_unit=dst_unit)
        if bridge:
            factor = float(bridge.get("factor"))
            converted = amount * factor
            review_note = " requires_review" if bridge.get("requires_review") else ""
            return converted, (
                f"Applied configured unit bridge {bridge.get('profile_id')} for '{flow_name}': "
                f"{amount} {src_unit_raw} -> {converted} {dst_unit_raw}. {bridge.get('description', '')}{review_note}"
            )

        raise RuntimeError(
            f"Brightway2 unit bridge missing for flow '{flow_name}': "
            f"source={getattr(record, 'unit', None)} ({src_unit}), "
            f"provider reference unit={provider.unit} ({dst_unit})."
        )

    def _resolve_method(self, method_spec: Any):
        if isinstance(method_spec, tuple):
            return method_spec
        if isinstance(method_spec, list):
            return tuple(method_spec)

        methods = list(bd.methods)

        if method_spec:
            target = str(method_spec).strip().lower()

            for method in methods:
                if str(method).strip().lower() == target:
                    return method

            for method in methods:
                if target in " ".join(str(x).lower() for x in method):
                    return method

        if not methods:
            raise RuntimeError(
                "No Brightway2 LCIA methods are available in the current project."
            )
        return methods[0]

    def _run_lca_total(self, fg_key: tuple[str, str], method: Any) -> float:
        fu = {fg_key: 1.0}
        lca = bc.LCA(fu, method)
        lca.lci()
        lca.lcia()
        return float(lca.score)

    def _build_brightway_contribution_hotspots(
        self,
        *,
        provider_hits: list[dict[str, Any]],
        method: Any,
        total_impact: float,
    ) -> tuple[list[ContributionItem], list[ContributionItem], dict[str, Any]]:
        """
        Compute real LCIA contribution of each foreground technosphere input.

        For each foreground exchange, create a temporary one-input foreground process:
            FU -> temp process -> selected background provider
        Then run Brightway2 LCIA. This measures the characterized impact of the
        selected provider scaled by the converted exchange amount. It is slower
        than matrix slicing but robust across Brightway2 versions and avoids the
        previous amount-proportional proxy hotspot.
        """
        contrib_db = bd.Database(self.contribution_db_name)
        if self.contribution_db_name not in bd.databases:
            contrib_db.register()

        stage_map: dict[str, float] = {}
        flow_items: list[ContributionItem] = []
        audit_items: list[dict[str, Any]] = []
        unit = self._method_unit(method)

        temp_data: dict[tuple[str, str], dict[str, Any]] = {}
        for idx, hit in enumerate(provider_hits):
            if hit.get("exchange_type") == "external_factor":
                stage = str(hit.get("stage") or "unknown")
                flow = str(hit.get("flow_name") or "unknown")
                score = float(hit.get("converted_amount") or 0.0)
                stage_map[stage] = stage_map.get(stage, 0.0) + score
                share = score / total_impact if abs(total_impact) > 1e-12 else None
                metadata = {
                    "source": "source_alignment_external_factor",
                    "record_id": hit.get("record_id"),
                    "stage": stage,
                    "exchange_type": "external_factor",
                    "provider_name": hit.get("provider_name"),
                    "converted_amount": score,
                    "provider_unit": hit.get("provider_unit"),
                    "status": "ok",
                    "external_factor": hit.get("external_factor"),
                    "resolution_decision": hit.get("resolution_decision"),
                    "review_state": hit.get("review_state"),
                    "mapping_path": hit.get("mapping_path"),
                    "needs_attention": hit.get("needs_attention"),
                    "attention_reason": hit.get("attention_reason"),
                    "risk_level": hit.get("risk_level"),
                    "manual_review_reason": hit.get("manual_review_reason"),
                }
                metadata = {k: v for k, v in metadata.items() if v is not None}
                flow_items.append(
                    ContributionItem(
                        name=flow,
                        level="flow",
                        contribution_value=score,
                        contribution_share=share,
                        unit=unit,
                        metadata=metadata,
                    )
                )
                audit_items.append(dict(metadata, contribution_value=score, contribution_share=share))
                continue
            if hit.get("exchange_type") == "biosphere_omitted":
                stage = str(hit.get("stage") or "unknown")
                flow = str(hit.get("flow_name") or "unknown")
                score = 0.0
                stage_map[stage] = stage_map.get(stage, 0.0) + score
                metadata = {
                    "source": "method_aware_biosphere_indicator_omission",
                    "record_id": hit.get("record_id"),
                    "stage": stage,
                    "exchange_type": hit.get("exchange_type"),
                    "provider_name": hit.get("provider_name"),
                    "converted_amount": score,
                    "provider_unit": hit.get("provider_unit"),
                    "status": "omitted",
                    "reason": hit.get("reason"),
                    "method_name": hit.get("method_name"),
                    "calculation_effect": hit.get("calculation_effect"),
                }
                metadata = {k: v for k, v in metadata.items() if v is not None}
                flow_items.append(
                    ContributionItem(
                        name=flow,
                        level="flow",
                        contribution_value=score,
                        contribution_share=(0.0 if abs(total_impact) > 1e-12 else None),
                        unit=unit,
                        metadata=metadata,
                    )
                )
                audit_items.append(dict(metadata, contribution_value=score, contribution_share=0.0))
                continue

            code = self._slug(f"contribution_{idx}_{hit.get('record_id')}_{hit.get('flow_name')}")
            key = (self.contribution_db_name, code)
            exchange_type = str(hit.get("exchange_type") or "technosphere")
            input_key = tuple(hit.get("biosphere_key") or hit.get("provider_key"))
            temp_exchange = {
                "input": input_key,
                "amount": float(hit.get("converted_amount") or 0.0),
                "type": "biosphere" if exchange_type == "biosphere" else "technosphere",
                "name": hit.get("flow_name"),
                "unit": hit.get("provider_unit"),
            }
            temp_data[key] = {
                "name": f"Contribution probe - {hit.get('flow_name')}",
                "reference product": f"contribution probe - {hit.get('flow_name')}",
                "unit": "unit",
                "location": "GLO",
                "database": self.contribution_db_name,
                "code": code,
                "type": "process",
                "exchanges": [
                    {
                        "input": key,
                        "amount": 1.0,
                        "type": "production",
                        "name": f"Contribution probe - {hit.get('flow_name')}",
                        "unit": "unit",
                    },
                    temp_exchange,
                ],
            }

        contrib_db.write(temp_data)

        for idx, hit in enumerate(provider_hits):
            if hit.get("exchange_type") == "external_factor":
                continue
            if hit.get("exchange_type") == "biosphere_omitted":
                continue

            code = self._slug(f"contribution_{idx}_{hit.get('record_id')}_{hit.get('flow_name')}")
            key = (self.contribution_db_name, code)
            try:
                score = self._run_lca_total(key, method)
                status = "ok"
                error = None
            except Exception as e:
                score = 0.0
                status = "failed"
                error = f"{type(e).__name__}: {e}"

            stage = str(hit.get("stage") or "unknown")
            flow = str(hit.get("flow_name") or "unknown")
            stage_map[stage] = stage_map.get(stage, 0.0) + score

            share = score / total_impact if abs(total_impact) > 1e-12 else None
            metadata = {
                "source": "brightway2_real_exchange_lcia",
                "record_id": hit.get("record_id"),
                "stage": stage,
                "exchange_type": hit.get("exchange_type"),
                "provider_key": hit.get("provider_key"),
                "provider_name": hit.get("provider_name"),
                "biosphere_key": hit.get("biosphere_key"),
                "biosphere_name": hit.get("biosphere_name"),
                "biosphere_categories": hit.get("biosphere_categories"),
                "biosphere_mapping_audit": hit.get("biosphere_mapping_audit"),
                "reference_product": hit.get("reference_product"),
                "location": hit.get("location"),
                "converted_amount": hit.get("converted_amount"),
                "provider_unit": hit.get("provider_unit"),
                "status": status,
                "resolution_decision": hit.get("resolution_decision"),
                "review_state": hit.get("review_state"),
                "mapping_path": hit.get("mapping_path"),
                "needs_attention": hit.get("needs_attention"),
                "attention_reason": hit.get("attention_reason"),
                "llm_reviewer_decision": hit.get("llm_reviewer_decision"),
                "llm_reviewer_match_type": hit.get("llm_reviewer_match_type"),
                "llm_reviewer_confidence": hit.get("llm_reviewer_confidence"),
                "llm_reviewer_used": hit.get("llm_reviewer_used"),
                "llm_reviewer_required_human_check": hit.get("llm_reviewer_required_human_check"),
                "reviewer_final_reasons": hit.get("reviewer_final_reasons"),
                "requested_location": hit.get("requested_location"),
                "selected_location": hit.get("selected_location"),
                "location_match_type": hit.get("location_match_type"),
                "geography_resolution": hit.get("geography_resolution"),
                "location_fallback_order": hit.get("location_fallback_order"),
                "candidate_locations_seen": hit.get("candidate_locations_seen"),
                "geography_warning": hit.get("geography_warning"),
            }
            metadata = {k: v for k, v in metadata.items() if v is not None}
            if error:
                metadata["error"] = error

            flow_items.append(
                ContributionItem(
                    name=flow,
                    level="flow",
                    contribution_value=float(score),
                    contribution_share=share,
                    unit=unit,
                    metadata=metadata,
                )
            )
            audit_items.append(dict(metadata, contribution_value=float(score), contribution_share=share))

        stage_items = [
            ContributionItem(
                name=stage,
                level="stage",
                contribution_value=float(value),
                contribution_share=(value / total_impact if abs(total_impact) > 1e-12 else None),
                unit=unit,
                metadata={"source": "brightway2_real_exchange_lcia"},
            )
            for stage, value in sorted(stage_map.items(), key=lambda x: x[1], reverse=True)
        ]

        flow_items.sort(key=lambda x: x.contribution_value, reverse=True)
        audit = {
            "method": "per_foreground_exchange_brightway2_lcia_rerun",
            "status": "ok" if all(x.get("status") in {"ok", "omitted"} for x in audit_items) else "partial_failure",
            "items": audit_items,
            "sum_flow_contributions": float(sum(x.contribution_value for x in flow_items)),
            "baseline_total_impact": float(total_impact),
        }
        return stage_items, flow_items, audit

    def _method_name(self, method: Any) -> str:
        if isinstance(method, tuple):
            return " / ".join(str(x) for x in method)
        return str(method)

    def _method_unit(self, method: Any) -> str:
        try:
            meta = bd.methods[method]
            unit = meta.get("unit")
            if unit:
                return str(unit)
        except Exception:
            pass
        return "impact points"

    def _slug(self, text: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(text).strip().lower())
        return re.sub(r"_+", "_", s).strip("_") or "foreground_process"


class _LLMLCABiosphereResult:
    """Compatibility object for a resolved Brightway biosphere flow."""

    def __init__(self, *, resolver_result, original_result=None, record=None, amount=None):
        self.resolver_result = dict(resolver_result or {})
        self.original_result = original_result
        self.record = record

        key = (
            self.resolver_result.get("biosphere_key")
            or self.resolver_result.get("brightway_key")
            or self.resolver_result.get("selected_flow_key")
            or self.resolver_result.get("flow_key")
            or self.resolver_result.get("key")
        )
        self.key = tuple(key) if key is not None else None
        self.flow_key = self.key
        self.biosphere_key = self.key
        self.selected_flow_key = self.key
        self.brightway_key = self.key
        self.input = self.key
        self.exchange_input = self.key

        self.status = "ok"
        self.resolution_status = "resolved"
        self.reason = "resolved_by_database_grounded_biosphere_flow_resolver"

        self.record_id = self._first(
            self.resolver_result.get("record_id"),
            self._get(record, "record_id"),
            self._get(record, "row_id"),
            self._get(record, "id"),
        )

        self.flow_name = self._first(
            self.resolver_result.get("flow_name"),
            self._get(record, "flow_name"),
            self._get(record, "name"),
            self._get(record, "flow"),
            self._get(record, "original_name"),
            self._get(record, "input_name"),
        )

        self.name = self._first(
            self.resolver_result.get("selected_name"),
            self.resolver_result.get("name"),
            self.resolver_result.get("actual_biosphere_name"),
            self.flow_name,
        )

        cats = self._first(
            self.resolver_result.get("selected_categories"),
            self.resolver_result.get("categories"),
            self.resolver_result.get("actual_biosphere_categories"),
            (),
        )
        self.categories = tuple(cats) if isinstance(cats, (list, tuple)) else (cats,)

        self.unit = self._first(
            self.resolver_result.get("selected_unit"),
            self.resolver_result.get("unit"),
            self.resolver_result.get("actual_biosphere_unit"),
            "kilogram",
        )

        self.database = self.key[0] if self.key else "biosphere3"
        self.code = self.key[1] if self.key and len(self.key) > 1 else None

        amount_candidates = [
            self.resolver_result.get("amount"),
            self.resolver_result.get("converted_amount"),
            amount,
            self._get(original_result, "amount"),
            self._get(record, "amount"),
            self._get(record, "converted_amount"),
            self._get(record, "normalized_amount"),
            self._get(record, "value"),
            self._get(record, "quantity"),
        ]
        self.amount = None
        for x in amount_candidates:
            if x is None or x == "":
                continue
            try:
                self.amount = float(x)
                break
            except Exception:
                pass

        self.actual_biosphere_name = self.name
        self.actual_biosphere_categories = self.categories
        self.actual_biosphere_unit = self.unit
        self.actual_biosphere_key = self.key

        self.matched = True
        self.is_resolved = True

        audit = self.resolver_result.get("audit")
        if not isinstance(audit, dict):
            audit = {}
        audit.setdefault("runtime_biosphere_resolver_used", True)
        audit.setdefault("biosphere_resolution", {
            "status": self.status,
            "reason": self.reason,
            "record_id": self.record_id,
            "flow_name": self.flow_name,
            "selected_name": self.name,
            "selected_categories": self.categories,
            "selected_unit": self.unit,
            "key": self.key,
            "candidate_count": self.resolver_result.get("candidate_count"),
            "tie_breaker": self.resolver_result.get("tie_breaker"),
            "assumption_required": self.resolver_result.get("assumption_required"),
            "assumption_reason": self.resolver_result.get("assumption_reason"),
            "risk_level": self.resolver_result.get("risk_level"),
        })
        self.audit = audit

        self.search_audit = self.resolver_result.get("search_audit") or {}
        self.rule = self.resolver_result.get("rule") or {}
        self.llm_result = self.resolver_result.get("llm_result")

    @staticmethod
    def _first(*xs):
        for x in xs:
            if x is not None and x != "":
                return x
        return None

    @staticmethod
    def _get(obj, key, default=None):
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        try:
            return getattr(obj, key)
        except Exception:
            return default

    def get(self, key, default=None):
        return self.resolver_result.get(key, default)

    def __getitem__(self, key):
        return self.resolver_result[key]

    def __contains__(self, key):
        return key in self.resolver_result

    def __getattr__(self, attr):
        aliases = {
            "flow": "name",
            "flow_categories": "categories",
            "flow_unit": "unit",
        }
        if attr in aliases:
            return getattr(self, aliases[attr])
        if attr in self.resolver_result:
            return self.resolver_result[attr]
        if attr.startswith("_"):
            raise AttributeError(attr)
        return None

    def __repr__(self):
        return (
            "_LLMLCABiosphereResult("
            f"status={self.status!r}, "
            f"record_id={self.record_id!r}, "
            f"flow_name={self.flow_name!r}, "
            f"name={self.name!r}, "
            f"unit={self.unit!r}, "
            f"amount={self.amount!r}, "
            f"key={self.key!r})"
        )


def _llm_lca_resolve_failed_biosphere_result(record=None, biosphere_result=None, amount=None):
    """Resolve failed direct biosphere mapping using actual local biosphere3."""

    try:
        from src.lca_backend import biosphere_flow_resolver as _bfr
        import inspect
    except Exception as e:
        return {
            "status": "failed",
            "reason": "could_not_import_biosphere_flow_resolver",
            "error": repr(e),
        }

    def _get(obj, key, default=None):
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        try:
            return getattr(obj, key)
        except Exception:
            return default

    flow_name = (
        _get(biosphere_result, "flow_name")
        or _get(biosphere_result, "name")
        or _get(record, "flow_name")
        or _get(record, "name")
        or _get(record, "flow")
        or _get(record, "original_name")
        or _get(record, "input_name")
    )

    record_id = (
        _get(biosphere_result, "record_id")
        or _get(record, "record_id")
        or _get(record, "row_id")
        or _get(record, "id")
    )

    if not flow_name:
        return {
            "status": "failed",
            "reason": "no_flow_name_available_for_biosphere_resolution",
            "record_type": type(record).__name__,
            "biosphere_result_type": type(biosphere_result).__name__,
            "record_repr": repr(record)[:1000],
            "biosphere_result_repr": repr(biosphere_result)[:1000],
        }

    resolver = None
    for entrypoint in (
        "resolve_biosphere_flow",
        "resolve_flow",
        "resolve_biosphere_emission",
        "resolve",
    ):
        fn = getattr(_bfr, entrypoint, None)
        if callable(fn):
            resolver = fn
            break

    if resolver is None:
        return {
            "status": "failed",
            "reason": "biosphere_flow_resolver_has_no_callable_entrypoint",
            "flow_name": flow_name,
            "record_id": record_id,
        }

    try:
        sig = inspect.signature(resolver)
        kwargs = {}
        original_audit = _get(biosphere_result, "audit")
        if not isinstance(original_audit, dict):
            original_audit = {}
        rule = original_audit.get("rule") if isinstance(original_audit.get("rule"), dict) else {}

        if "flow_name" in sig.parameters:
            kwargs["flow_name"] = flow_name
        elif "raw_flow_name" in sig.parameters:
            kwargs["raw_flow_name"] = flow_name
        elif "name" in sig.parameters:
            kwargs["name"] = flow_name

        if "record_id" in sig.parameters:
            kwargs["record_id"] = record_id

        if "biosphere_db" in sig.parameters:
            kwargs["biosphere_db"] = "biosphere3"

        resolver_unit = (
            rule.get("unit")
            or original_audit.get("target_unit")
            or original_audit.get("unit")
            or _get(record, "unit")
        )
        if "unit" in sig.parameters and resolver_unit:
            kwargs["unit"] = resolver_unit
        if "rule" in sig.parameters and rule:
            kwargs["rule"] = rule
        preferred_categories = rule.get("preferred_categories") if isinstance(rule.get("preferred_categories"), list) else None
        if not preferred_categories:
            flow_type = str(_get(record, "flow_type") or "").strip().lower()
            semantic_class = str(_get(record, "semantic_class") or "").strip().lower()
            if flow_type == "resource_flow" or semantic_class == "biosphere_resource_input":
                preferred_categories = ["natural resource"]
        if "preferred_categories" in sig.parameters and preferred_categories:
            kwargs["preferred_categories"] = preferred_categories

        result = resolver(**kwargs)
    except Exception as e:
        return {
            "status": "failed",
            "reason": "biosphere_flow_resolver_call_failed",
            "error": repr(e),
            "flow_name": flow_name,
            "record_id": record_id,
        }

    if not isinstance(result, dict):
        return {
            "status": "failed",
            "reason": "biosphere_flow_resolver_returned_non_dict",
            "flow_name": flow_name,
            "record_id": record_id,
            "result_repr": repr(result),
        }

    key = (
        result.get("biosphere_key")
        or result.get("brightway_key")
        or result.get("selected_flow_key")
        or result.get("flow_key")
        or result.get("key")
    )

    status = str(result.get("status") or result.get("resolution_status") or "").lower()

    if status not in {"ok", "resolved", "success"} or not key:
        return {
            "status": "failed",
            "reason": "biosphere_flow_resolver_did_not_resolve",
            "flow_name": flow_name,
            "record_id": record_id,
            "resolver_result": result,
        }

    try:
        from src.biosphere.biosphere_mapper import _amount_to_target_unit, _safe_float

        raw_amount = _safe_float(_get(record, "amount"))
        raw_unit = _get(record, "unit")
        selected_unit = (
            result.get("selected_unit")
            or result.get("unit")
            or result.get("actual_biosphere_unit")
        )
        if raw_amount is not None and selected_unit:
            converted_amount, unit_note, converted_unit = _amount_to_target_unit(raw_amount, raw_unit, selected_unit)
            result["amount"] = converted_amount
            result["converted_amount"] = converted_amount
            result["unit"] = converted_unit
            if unit_note:
                audit = result.get("audit") if isinstance(result.get("audit"), dict) else {}
                audit["unit_note"] = unit_note
                result["audit"] = audit
    except Exception:
        pass

    return _LLMLCABiosphereResult(
        resolver_result=result,
        original_result=biosphere_result,
        record=record,
        amount=amount,
    )

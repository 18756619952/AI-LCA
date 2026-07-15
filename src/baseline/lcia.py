from __future__ import annotations

from typing import Any

from src.input_processing.schema import ContributionItem, LCAResult, StructuredLCI
from src.lca_backend.lca_runner import LCAConfig, LCARunner


DEFAULT_IMPACT_METHOD = ("IPCC 2021", "climate change", "global warming potential (GWP100)")


def run_baseline_lcia(
    *,
    structured_lci: StructuredLCI,
    target_metric: str,
    project: str,
    database: str,
    impact_method: Any = DEFAULT_IMPACT_METHOD,
    foreground_db: str = "",
    contribution_db: str = "",
) -> LCAResult:
    if str(target_metric or "").lower() == "direct_co2":
        return _direct_co2_result(structured_lci)
    if str(target_metric or "").lower() == "direct_ghg_gwp100":
        return _direct_ghg_gwp100_result(structured_lci)
    external_items, external_total = _external_factor_contributions(structured_lci, unit="kg CO2-Eq")
    if _has_only_external_factor_records(structured_lci):
        return _external_factor_only_result(structured_lci, external_items, external_total)
    runner = LCARunner(
        LCAConfig(
            brightway_project=project,
            database_name=database,
            brightway_foreground_db=foreground_db or "llm_lca_foreground",
            brightway_contribution_db=contribution_db or (f"{foreground_db}_contribution" if foreground_db else "llm_lca_foreground_contribution"),
            impact_method=impact_method or DEFAULT_IMPACT_METHOD,
            strict_provider_id_match=True,
        )
    )
    try:
        result = runner.run_baseline(structured_lci)
    except Exception:
        raise
    if external_items and not _result_already_includes_external_factors(result):
        result = _merge_external_factor_result(result, external_items, external_total)
    return result


def _external_factor_contributions(structured_lci: StructuredLCI, *, unit: str) -> tuple[list[ContributionItem], float]:
    flow_items: list[ContributionItem] = []
    total = 0.0
    for record in structured_lci.records:
        meta = record.metadata if isinstance(record.metadata, dict) else {}
        factor = meta.get("external_factor") if isinstance(meta.get("external_factor"), dict) else {}
        if factor.get("factor_value", factor.get("value")) is None:
            continue
        contribution = _external_factor_record_contribution(record, factor)
        if contribution is None:
            continue
        total += contribution
        flow_items.append(
            ContributionItem(
                name=record.flow_name,
                level="flow",
                contribution_value=contribution,
                contribution_share=None,
                unit=unit,
                metadata={
                    "record_id": record.record_id,
                    "stage": record.stage,
                    "exchange_type": "external_factor",
                    "external_factor": factor,
                    "target_metric": "gwp100",
                },
            )
        )
    return flow_items, total


def _has_only_external_factor_records(structured_lci: StructuredLCI) -> bool:
    has_external = False
    for record in structured_lci.records:
        meta = record.metadata if isinstance(record.metadata, dict) else {}
        factor = meta.get("external_factor") if isinstance(meta.get("external_factor"), dict) else {}
        if factor.get("factor_value", factor.get("value")) is not None:
            has_external = True
            continue
        return False
    return has_external


def _result_already_includes_external_factors(result: LCAResult) -> bool:
    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    if metadata.get("external_factor_total_impact") is not None:
        return True
    if metadata.get("external_factor_total") is not None:
        return True
    for item in result.flow_contributions or []:
        item_meta = item.metadata if isinstance(item.metadata, dict) else {}
        if item_meta.get("exchange_type") == "external_factor":
            return True
        if item_meta.get("external_factor"):
            return True
    return False


def _external_factor_only_result(
    structured_lci: StructuredLCI,
    external_items: list[ContributionItem],
    external_total: float,
) -> LCAResult:
    for item in external_items:
        item.contribution_share = item.contribution_value / external_total if abs(external_total) > 1e-12 else None
    stage_totals: dict[str, float] = {}
    record_stage = {record.record_id: record.stage for record in structured_lci.records}
    for item in external_items:
        stage = str(record_stage.get(str(item.metadata.get("record_id") or ""), "foreground"))
        stage_totals[stage] = stage_totals.get(stage, 0.0) + item.contribution_value
    stage_items = [
        ContributionItem(
            name=stage,
            level="stage",
            contribution_value=value,
            contribution_share=value / external_total if abs(external_total) > 1e-12 else None,
            unit="kg CO2-Eq",
            metadata={"calculation_mode": "external_factor_only_gwp100"},
        )
        for stage, value in sorted(stage_totals.items(), key=lambda x: x[1], reverse=True)
    ]
    return LCAResult(
        total_impact=external_total,
        impact_unit="kg CO2-Eq",
        method_name="hybrid source-aligned external-factor GWP100",
        stage_contributions=stage_items,
        flow_contributions=sorted(external_items, key=lambda x: x.contribution_value, reverse=True),
        metadata={
            "calculation_mode": "external_factor_only_gwp100",
            "note": "No database/biosphere exchanges were materialized; result is the sum of explicit source-aligned external factors.",
        },
    )


def _merge_external_factor_result(
    result: LCAResult,
    external_items: list[ContributionItem],
    external_total: float,
) -> LCAResult:
    total = float(result.total_impact or 0.0) + external_total
    merged_flows = [*result.flow_contributions, *external_items]
    for item in merged_flows:
        item.contribution_share = item.contribution_value / total if abs(total) > 1e-12 else None
    stage_totals: dict[str, float] = {}
    for item in result.stage_contributions:
        stage_totals[item.name] = stage_totals.get(item.name, 0.0) + item.contribution_value
    for item in external_items:
        stage = str(item.metadata.get("stage") or "external_factor")
        stage_totals[stage] = stage_totals.get(stage, 0.0) + item.contribution_value
    stage_items = [
        ContributionItem(
            name=stage,
            level="stage",
            contribution_value=value,
            contribution_share=value / total if abs(total) > 1e-12 else None,
            unit=result.impact_unit,
            metadata={"calculation_mode": "hybrid_bw2_plus_external_factor"},
        )
        for stage, value in sorted(stage_totals.items(), key=lambda x: x[1], reverse=True)
    ]
    metadata = dict(result.metadata or {})
    metadata.update(
        {
            "calculation_mode": "hybrid_bw2_plus_external_factor",
            "bw2_total_before_external_factor": result.total_impact,
            "external_factor_total": external_total,
        }
    )
    return LCAResult(
        total_impact=total,
        impact_unit=result.impact_unit,
        method_name=f"{result.method_name} + explicit external factors",
        stage_contributions=stage_items,
        flow_contributions=sorted(merged_flows, key=lambda x: x.contribution_value, reverse=True),
        metadata=metadata,
    )


def _direct_co2_result(structured_lci: StructuredLCI) -> LCAResult:
    flow_items: list[ContributionItem] = []
    stage_totals: dict[str, float] = {}
    total = 0.0
    for record in structured_lci.records:
        meta = record.metadata if isinstance(record.metadata, dict) else {}
        policy = meta.get("calculation_policy") if isinstance(meta.get("calculation_policy"), dict) else {}
        factor = meta.get("external_factor") if isinstance(meta.get("external_factor"), dict) else {}
        is_external = policy.get("calculation_route") == "source_alignment_external_factor" or factor.get("factor_value") is not None
        contribution: float | None = None
        if is_external:
            contribution = _external_factor_record_contribution(record, factor)
        elif _is_co2_biosphere(record):
            contribution = _kg_co2(record.amount, record.unit)
        if contribution is None:
            continue
        total += contribution
        stage_totals[record.stage] = stage_totals.get(record.stage, 0.0) + contribution
        flow_items.append(
            ContributionItem(
                name=record.flow_name,
                level="flow",
                contribution_value=contribution,
                contribution_share=None,
                unit="kg CO2/FU",
                metadata={
                    "record_id": record.record_id,
                    "exchange_type": "external_factor" if is_external else "biosphere",
                    "target_metric": "direct_co2",
                },
            )
        )
    for item in flow_items:
        item.contribution_share = item.contribution_value / total if abs(total) > 1e-12 else None
    stage_items = [
        ContributionItem(
            name=stage,
            level="stage",
            contribution_value=value,
            contribution_share=value / total if abs(total) > 1e-12 else None,
            unit="kg CO2/FU",
            metadata={"target_metric": "direct_co2"},
        )
        for stage, value in sorted(stage_totals.items(), key=lambda x: x[1], reverse=True)
    ]
    return LCAResult(
        total_impact=total,
        impact_unit="kg CO2/FU",
        method_name="direct foreground CO2",
        stage_contributions=stage_items,
        flow_contributions=sorted(flow_items, key=lambda x: x.contribution_value, reverse=True),
        metadata={
            "calculation_mode": "direct_co2_sum",
            "note": "Only foreground direct CO2 biosphere rows and explicit external-factor CO2 contributions are summed.",
        },
    )


def _direct_ghg_gwp100_result(structured_lci: StructuredLCI) -> LCAResult:
    factors = {
        "carbon dioxide": 1.0,
        "co2": 1.0,
        "methane": 29.8,
        "ch4": 29.8,
        "nitrous oxide": 273.0,
        "n2o": 273.0,
        "dinitrogen monoxide": 273.0,
    }
    flow_items: list[ContributionItem] = []
    stage_totals: dict[str, float] = {}
    total = 0.0
    for record in structured_lci.records:
        if not _is_ghg_biosphere(record):
            continue
        factor = _direct_ghg_factor(record.flow_name, factors)
        if factor is None:
            continue
        contribution = _kg_co2(record.amount, record.unit) * factor
        total += contribution
        stage_totals[record.stage] = stage_totals.get(record.stage, 0.0) + contribution
        flow_items.append(
            ContributionItem(
                name=record.flow_name,
                level="flow",
                contribution_value=contribution,
                contribution_share=None,
                unit="kg CO2-Eq/FU",
                metadata={
                    "record_id": record.record_id,
                    "exchange_type": "biosphere",
                    "target_metric": "direct_ghg_gwp100",
                    "characterization_factor": factor,
                    "characterization_factor_source": "IPCC 2021 GWP100 screening factor",
                },
            )
        )
    for item in flow_items:
        item.contribution_share = item.contribution_value / total if abs(total) > 1e-12 else None
    stage_items = [
        ContributionItem(
            name=stage,
            level="stage",
            contribution_value=value,
            contribution_share=value / total if abs(total) > 1e-12 else None,
            unit="kg CO2-Eq/FU",
            metadata={"target_metric": "direct_ghg_gwp100"},
        )
        for stage, value in sorted(stage_totals.items(), key=lambda x: x[1], reverse=True)
    ]
    return LCAResult(
        total_impact=total,
        impact_unit="kg CO2-Eq/FU",
        method_name="direct foreground GHG GWP100",
        stage_contributions=stage_items,
        flow_contributions=sorted(flow_items, key=lambda x: x.contribution_value, reverse=True),
        metadata={
            "calculation_mode": "direct_ghg_gwp100_sum",
            "note": "Only foreground direct CO2, CH4, and N2O biosphere rows are characterized and summed.",
        },
    )


def _is_co2_biosphere(record: Any) -> bool:
    name = str(getattr(record, "flow_name", "") or "").lower()
    direction = str(getattr(record, "direction", "") or "").lower()
    flow_type = str(getattr(record, "flow_type", "") or "").lower()
    return (
        ("carbon dioxide" in name or "co2" in name)
        and ("emission" in direction or flow_type in {"biosphere", "emission", "elementary_flow"})
    )


def _is_ghg_biosphere(record: Any) -> bool:
    name = str(getattr(record, "flow_name", "") or "").lower()
    direction = str(getattr(record, "direction", "") or "").lower()
    flow_type = str(getattr(record, "flow_type", "") or "").lower()
    return (
        any(x in name for x in ("carbon dioxide", "co2", "methane", "ch4", "nitrous oxide", "n2o", "dinitrogen monoxide"))
        and ("emission" in direction or flow_type in {"biosphere", "emission", "elementary_flow"})
    )


def _direct_ghg_factor(flow_name: Any, factors: dict[str, float]) -> float | None:
    name = str(flow_name or "").lower()
    for key in ("nitrous oxide", "dinitrogen monoxide", "n2o", "methane", "ch4", "carbon dioxide", "co2"):
        if key in name:
            return factors[key]
    return None


def _kg_co2(amount: float, unit: str) -> float:
    u = str(unit or "").strip().lower()
    if u in {"g", "gram", "grams"}:
        return float(amount) / 1000.0
    if u in {"t", "ton", "tonne", "tonnes"}:
        return float(amount) * 1000.0
    return float(amount)


def _external_factor_record_contribution(record: Any, factor: dict[str, Any]) -> float | None:
    try:
        factor_value = float(factor.get("factor_value", factor.get("value")))
    except Exception:
        return None
    if factor.get("factor_base_amount") not in (None, ""):
        try:
            amount = float(factor.get("factor_base_amount"))
        except Exception:
            amount = float(getattr(record, "amount", 0.0))
    else:
        amount = float(getattr(record, "amount", 0.0))
    return amount * factor_value

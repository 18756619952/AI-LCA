"""Explicit, audited supply partitions for independent expert portfolios.

This module compiles scope, not new strategy parameters or expert opinions.
It calls the existing foreground builder and Brightway solver. Product-level
external factors remain labelled estimates; they are never database providers.
The historical automatic combination policy is not changed.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

from .io import write_json


def parameter(item: dict, interval: str, name: str) -> float:
    value = item.get("parameter_intervals", {}).get(interval, {}).get("parameters", {}).get(name, {}).get("value")
    if value is None:
        raise ValueError(f"missing explicit parameter: {item['scenario_id']} / {interval} / {name}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite portfolio parameter")
    return value


def pure_intensity(item: dict, interval: str) -> float:
    params = item.get("parameter_intervals", {}).get(interval, {}).get("parameters", {})
    if "substitute_intensity_ratio" in params:
        value = parameter(item, interval, "substitute_intensity_ratio")
    elif "relative_impact_reduction_percent" in params:
        value = 1 - parameter(item, interval, "relative_impact_reduction_percent") / 100
    else:
        raise ValueError("pure substitute intensity missing; cannot infer it from a whole-case reduction")
    if not 0 <= value <= 1:
        raise ValueError("unsupported substitute intensity")
    return value


def _fraction(value: float, label: str) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"invalid fraction: {label}")
    return value


def compile_record_partitions(*, case_model: dict, items: dict[str, dict],
                              interval: str, partitions: list[dict],
                              direct_strategy_ids: list[str]) -> tuple[dict, list[dict], list[dict]]:
    """Split a baseline demand BEFORE applying route-specific factors.

    Fractions are conditional on the parent stream. Each original record's
    shares must sum to one; caller records that scope convention explicitly.
    A pure substitute factor is applied only to its allocated share, avoiding
    a second application of its replacement ratio.
    """
    from src.optimization.intervals import _record_amount, _combined_multiplier

    case = deepcopy(case_model)
    selected = [deepcopy(items[sid]) for sid in direct_strategy_ids]
    audit = []
    seen = set()
    for partition in partitions:
        rid = partition["record_id"]
        if rid in seen:
            raise ValueError("duplicate record partition")
        seen.add(rid)
        matches = [r for r in case["records"] if r["record_id"] == rid]
        if len(matches) != 1:
            raise ValueError("partition target record missing or ambiguous")
        original = matches[0]
        amount = _record_amount(original)
        if amount is None or not original.get("input_key"):
            raise ValueError("partition requires an actual mapped baseline exchange")
        shares = [_fraction(c["share"], rid) for c in partition["components"]]
        if not math.isclose(sum(shares), 1, rel_tol=0, abs_tol=1e-10):
            raise ValueError("partition shares must sum to one")
        replacements = []
        for component, share in zip(partition["components"], shares):
            cid = f"{rid}::{component['name']}"
            clone = {**deepcopy(original), "record_id": cid,
                     "amount": amount * share, "converted_amount": amount * share,
                     "impact": float(original.get("impact") or 0) * share,
                     "portfolio_parent_record_id": rid,
                     "portfolio_component_share": share}
            replacements.append(clone)
            factors = []
            for spec in component.get("interventions", []):
                sid = spec["strategy_id"]
                item = deepcopy(items[sid])
                if rid not in item.get("affected_record_ids", []):
                    raise ValueError("strategy cannot be rebound to an unrelated record")
                if item.get("calculation_mode") not in {"external_factor", "ratio_replacement"}:
                    raise ValueError("partition factor requires an audited factor strategy")
                if spec["basis"] == "pure_substitute_intensity":
                    multiplier = pure_intensity(item, interval)
                elif spec["basis"] == "original_factor":
                    multiplier = _combined_multiplier(item)
                else:
                    raise ValueError("unknown partition factor basis")
                # This is a compiled conditional factor, not a changed source
                # parameter or a claim that less physical monomer is needed.
                item.update(calculation_mode="external_factor", target_scope="foreground_exchange",
                            affected_record_ids=[cid], selected_parameter_multiplier=multiplier,
                            portfolio_source_record_id=rid,
                            portfolio_scope_convention=partition["scope_convention"],
                            portfolio_source_parameter_preserved=True)
                if share > 0:
                    selected.append(item)
                factors.append({"strategy_id": sid, "basis": spec["basis"], "multiplier": multiplier})
            audit.append({"record_id": rid, "component_record_id": cid, "share": share,
                          "baseline_amount": amount, "allocated_amount": amount * share,
                          "unit": original.get("provider_unit") or original.get("unit"),
                          "factors": factors, "scope_convention": partition["scope_convention"],
                          "scope_origin": "explicit_system_combination_assumption",
                          "physical_substitute_inventory_created": False})
        index = case["records"].index(original)
        case["records"][index:index + 1] = replacements
    return case, selected, audit


def _run_original_engine(*, interval: str, selected: list[dict], case: dict,
                         mapping: dict, baseline: float, project: str, database: str) -> dict:
    from src.optimization.intervals import _run_combined_brightway_pathway, _unapplied_strategy_ids
    import bw2data as bd

    result = _run_combined_brightway_pathway(interval=interval, selected=selected,
        case_model=case, mapping_by_sid=mapping, baseline_total=baseline,
        project=project, database=database)
    if result.get("calculation_status") != "computed":
        raise RuntimeError(f"portfolio real LCIA failed (no percentage fallback): {result.get('reason')}")
    missing = _unapplied_strategy_ids(selected, result["applications"])
    if missing:
        raise RuntimeError(f"portfolio intervention not applied: {missing}")
    process = bd.get_activity(tuple(result["foreground_process_key"]))
    result["rebuilt_foreground_exchanges"] = [
        {k: (list(v) if k == "input" else v) for k, v in exc.as_dict().items()
         if k not in {"id", "output"}} for exc in process.exchanges()]
    return result


def _archive_foreground(result: dict, case: dict) -> list[str]:
    """The existing engine replaces its scratch DB; preserve the intermediate."""
    import bw2data as bd
    db = "hitl_portfolio_intermediates"
    key = (db, "virgin_" + uuid4().hex)
    if db not in bd.databases:
        bd.Database(db).register()
    process = bd.Database(db).new_activity(key[1], name=f"{case['case_id']} optimized virgin component",
        unit=case.get("functional_unit") or "unit", type="process")
    process.save()
    for exchange in result["rebuilt_foreground_exchanges"]:
        if exchange["type"] == "production":
            continue
        process.new_exchange(input=tuple(exchange["input"]), amount=exchange["amount"],
                             type=exchange["type"]).save()
    process.new_exchange(input=key, amount=1, type="production").save()
    return list(key)


def recalculate_scoped_portfolio(*, case_model: dict, items: dict[str, dict], interval: str,
                                partitions: list[dict], direct_strategy_ids: list[str],
                                product_mix: dict | None, mapping_by_sid: dict,
                                decisions: list[dict], dispositions: dict[str, dict],
                                expert_id: str, project: str, database: str,
                                output_dir: Path) -> dict:
    """Run a scoped virgin inventory, then (if requested) a whole-product mix.

    Expert ACCEPT/REVISE/SUPPLEMENT eligibility is checked independently of
    evidence qualification. Rejected/unsupported inputs cannot enter. No
    rating, source parameter, or expert final approval is generated here.
    """
    if not project.startswith(("hitl_isolated_", "TEST_FIXTURE")):
        raise ValueError("portfolio execution requires an isolated project")
    if any(d.get("expert_id") != expert_id for d in decisions):
        raise ValueError("cross-expert portfolio merge forbidden")
    decision_by_id = {}
    for decision in decisions:
        action = decision.get("decision") or decision.get("final_decision")
        for sid in decision.get("child_ids", [decision["strategy_id"]]):
            if sid in decision_by_id:
                raise ValueError("duplicate executable expert version")
            decision_by_id[sid] = action
    specified = set(direct_strategy_ids)
    specified.update(s["strategy_id"] for p in partitions for c in p["components"]
                     for s in c.get("interventions", []))
    if product_mix:
        specified.add(product_mix["strategy_id"])
    for sid in specified:
        if decision_by_id.get(sid) not in {"ACCEPT", "REVISE", "SUPPLEMENT"}:
            raise ValueError(f"not an eligible explicit expert strategy: {sid}")
        if sid not in items:
            raise ValueError("portfolio strategy has no validated standalone computation")
        item = items[sid]
        if item.get("calculation_status") != "computed":
            raise ValueError("portfolio strategy not computed")
        for name in ("functional_unit_consistency", "system_boundary_consistency",
                     "allocation_consistency", "functional_equivalence"):
            if item.get(name) in (None, "", "fail"):
                raise ValueError("unresolved executable methodology failure")
    if specified & set(dispositions):
        raise ValueError("included strategy also excluded")
    if set(items) != specified | set(dispositions):
        raise ValueError("every executable strategy requires an inclusion or an explicit disposition")
    if any(not d.get("reason") for d in dispositions.values()):
        raise ValueError("excluded strategy requires a concrete reason")

    case, selected, audit = compile_record_partitions(case_model=case_model, items=items,
        interval=interval, partitions=partitions, direct_strategy_ids=direct_strategy_ids)
    baseline = float(case_model["baseline_total_impact"])
    virgin = _run_original_engine(interval=interval, selected=selected, case=case,
        mapping=mapping_by_sid, baseline=baseline, project=project, database=database)
    result = deepcopy(virgin)
    mix_audit = None
    if product_mix:
        sid = product_mix["strategy_id"]
        item = deepcopy(items[sid])
        share = _fraction(parameter(item, interval, "replacement_ratio"), sid)
        key = _archive_foreground(virgin, case)
        intermediate = float(virgin["optimized_total_impact"])
        # A nonmapped additive term belongs to the intermediate, not the
        # database process. Preserve it exactly through the physical mix.
        additive = float(virgin.get("additive_baseline_contribution_total") or 0)
        derived = {**deepcopy(case_model), "records": [
            {"record_id": "optimized_virgin_product", "input_key": key,
             "amount": 1, "converted_amount": 1, "impact": intermediate - additive,
             "unit": case_model.get("functional_unit"), "exchange_type": "technosphere"}]}
        if product_mix["supply_basis"] == "validated_database_candidate":
            # The original singleton product-mix executor now receives the
            # already modified virgin inventory, preserving its physical mix.
            if additive:
                derived["records"].append({"record_id": "virgin_additive", "impact": additive})
            item["product_scope_baseline_impact"] = intermediate
            result = _run_original_engine(interval=interval, selected=[item], case=derived,
                mapping=mapping_by_sid, baseline=intermediate, project=project, database=database)
            mix_audit = {"strategy_id": sid, "share": share,
                "basis": "validated_database_candidate", "candidate": mapping_by_sid[sid],
                "optimized_virgin_foreground_key": key, "virgin_component_weight": 1-share}
        elif product_mix["supply_basis"] == "product_relative_factor":
            intensity = pure_intensity(item, interval)
            # A product-level factor cannot be rebound to propylene. It is a
            # calibrated GWP estimate for the recycled PRODUCT per original FU.
            # Explicitly retain it as a nonmapped contribution, not a fake LCI.
            derived["records"][0].update(amount=1-share, converted_amount=1-share,
                impact=(intermediate-additive)*(1-share))
            if additive:
                derived["records"].append({"record_id": "virgin_additive", "impact": additive*(1-share)})
            derived["records"].append({"record_id": "recycled_product_external_contribution",
                "impact": baseline * intensity * share,
                "flow_name": "Recycled product GWP calibrated to original product baseline; factor estimate, no synthetic physical LCI"})
            result = _run_original_engine(interval=interval, selected=[], case=derived,
                mapping={}, baseline=baseline, project=project, database=database)
            mix_audit = {"strategy_id": sid, "share": share, "pure_product_intensity_ratio": intensity,
                "basis": "product_relative_factor", "calibration_baseline_gwp_per_original_fu": baseline,
                "external_factor_contribution": baseline*intensity*share,
                "optimized_virgin_foreground_key": key, "virgin_component_weight": 1-share,
                "source_verification": item.get("parameter_verification_status"),
                "physical_recycled_product_lci_created": False}
            result["applications"].append({"scenario_id": sid, "interval": interval,
                "record_id": "product_scope",
                "combined_application_status": "applied_as_product_relative_factor_mix",
                "virgin_component_weight": 1-share,
                "recycled_product_external_contribution": baseline*intensity*share,
                "physical_recycled_product_lci_created": False})
        else:
            raise ValueError("unsupported product-mix evidence basis")
        result["applications"] = [*deepcopy(virgin["applications"]), *result["applications"]]
        result["baseline_total_impact"] = baseline
        result["impact_reduction"] = baseline-result["optimized_total_impact"]
        result["impact_reduction_percent"] = 100*result["impact_reduction"]/baseline
    applied = {app.get("scenario_id") for app in result["applications"]
               if str(app.get("combined_application_status", "")).startswith("applied")}
    zero_scope = {sid for sid in specified if sid not in applied and
                  any(f["strategy_id"] == sid for a in audit for f in a["factors"]) and
                  all(a["share"] == 0 for a in audit if any(f["strategy_id"] == sid for f in a["factors"]))}
    missing = specified - applied - zero_scope
    if missing:
        raise RuntimeError(f"portfolio falsely claims an unapplied strategy: {sorted(missing)}")
    result.update(expert_id=expert_id, case_id=case_model["case_id"],
        selected_strategy_ids=sorted(specified), source_decisions_preserved=True,
        original_source_parameters_preserved=True, source_expert_approval_created=False,
        partition_audit=audit, product_mix_audit=mix_audit,
        excluded_strategy_dispositions=deepcopy(dispositions),
        zero_applicable_scope_strategy_ids=sorted(zero_scope),
        calculation_basis="scoped_portfolio_existing_foreground_lcia_with_explicit_factor_components",
        scientific_status="EXPLORATORY_SCOPE_ASSUMPTIONS_NOT_NEW_EXPERT_APPROVAL",
        no_percentage_reduction_sum=True)
    write_json(output_dir/"scoped_case_model.json", case, overwrite=False)
    write_json(output_dir/"compiled_items.json", selected, overwrite=False)
    write_json(output_dir/"virgin_component_result.json", virgin, overwrite=False)
    write_json(output_dir/"portfolio_result.json", result, overwrite=False)
    return result

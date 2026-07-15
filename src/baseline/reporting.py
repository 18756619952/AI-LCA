from __future__ import annotations

from typing import Any

from src.input_processing.schema import LCAResult

from .schema import (
    BaselineRowContract,
    CandidateEvaluation,
    ComputabilityDecision,
    DECISION_INCLUDED_BW2_PROVIDER,
    DECISION_INCLUDED_EXTERNAL_FACTOR,
    DECISION_UNRESOLVED_NONBLOCKING,
    MaterializedExchange,
)


def row_audit_rows(
    *,
    rows: list[Any],
    contracts: list[BaselineRowContract],
    evaluations: list[CandidateEvaluation],
    decisions: list[ComputabilityDecision],
    exchanges: list[MaterializedExchange],
    result: LCAResult | None,
) -> list[dict[str, Any]]:
    row_by_id = {str((r.to_dict() if hasattr(r, "to_dict") else r).get("record_id") or ""): (r.to_dict() if hasattr(r, "to_dict") else dict(r)) for r in rows}
    contract_by_id = {c.record_id: c for c in contracts}
    decision_by_id = {d.record_id: d for d in decisions}
    exchange_by_id = {e.record_id: e for e in exchanges}
    evals_by_id: dict[str, list[CandidateEvaluation]] = {}
    for ev in evaluations:
        evals_by_id.setdefault(ev.record_id, []).append(ev)
    contribution_by_id = _contribution_by_id(result)
    out: list[dict[str, Any]] = []
    for rid, row in row_by_id.items():
        contract = contract_by_id.get(rid)
        decision = decision_by_id.get(rid)
        exchange = exchange_by_id.get(rid)
        accepted = [e for e in evals_by_id.get(rid, []) if e.decision == "accept"]
        rejected = [e for e in evals_by_id.get(rid, []) if e.decision != "accept"]
        selected = decision.selected_candidate if decision and isinstance(decision.selected_candidate, dict) else {}
        best = accepted[0] if accepted else None
        accepted_candidate = (
            selected.get("activity_name")
            or selected.get("provider_name")
            or selected.get("candidate_name")
            or (best.provider_name if best else "")
        )
        accepted_reference_product = (
            selected.get("reference_product_name")
            or selected.get("reference_product")
            or (best.reference_product if best else "")
        )
        accepted_location = selected.get("location") or (best.location if best else "")
        accepted_unit = selected.get("reference_unit") or selected.get("unit") or (best.unit if best else "")
        selected_eval = selected.get("evaluation") if isinstance(selected.get("evaluation"), dict) else {}
        accepted_status = selected_eval.get("status") or (best.status if best else "")
        accepted_reasons = selected_eval.get("reasons") or (best.reasons if best else [])
        out.append(
            {
                "record_id": rid,
                "flow_name": row.get("flow_name"),
                "amount": row.get("amount"),
                "unit": row.get("unit"),
                "direction": row.get("direction"),
                "flow_type": row.get("flow_type"),
                "category": row.get("category"),
                "stage": row.get("stage"),
                "chosen_role": contract.chosen_role if contract else "",
                "role_rationale": contract.rationale if contract else "",
                "contract_confidence": contract.confidence if contract else "",
                "unit_dimension": contract.unit_dimension if contract else "",
                "provider_family": contract.provider_family if contract else "",
                "retrieval_queries": contract.retrieval_queries if contract else [],
                "accepted_candidate": accepted_candidate,
                "accepted_reference_product": accepted_reference_product,
                "accepted_location": accepted_location,
                "accepted_unit": accepted_unit,
                "accepted_candidate_status": accepted_status,
                "accepted_candidate_reasons": accepted_reasons,
                "rejected_candidate_count": len(rejected),
                "final_status": decision.final_status if decision else "",
                "calculation_route": decision.calculation_route if decision else "",
                "decision_reason": decision.reason if decision else "",
                "include_in_lcia": decision.include_in_lcia if decision else False,
                "review_required": decision.review_required if decision else False,
                "materialized_exchange_type": exchange.exchange_type if exchange else "",
                "contribution_value": contribution_by_id.get(rid, {}).get("contribution_value"),
                "contribution_share": contribution_by_id.get(rid, {}).get("contribution_share"),
            }
        )
    return out


def readable_report(
    *,
    case_spec: dict[str, Any],
    source_profile: dict[str, Any],
    row_audit: list[dict[str, Any]],
    result: LCAResult | None,
    validity: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# LCI-First Baseline Report")
    lines.append("")
    lines.append("## Case Context")
    lines.append(f"- Case id: {case_spec.get('case_id')}")
    lines.append(f"- Product: {case_spec.get('product_name') or 'inferred/unspecified'}")
    lines.append(f"- Functional unit: {case_spec.get('functional_unit') or 'inferred/unspecified'}")
    lines.append(f"- System boundary: {case_spec.get('system_boundary') or 'inferred/unspecified'}")
    lines.append(f"- Target metric: {source_profile.get('target_metric')}")
    if source_profile.get("source_reference_value") is not None:
        lines.append(f"- Source comparison value: {source_profile.get('source_reference_value')} {source_profile.get('source_reference_unit') or ''}")
    lines.append("")
    lines.append("## Baseline Result")
    if result is None:
        lines.append(f"- Status: {validity.get('result_class')}")
    else:
        lines.append(f"- Total impact: {result.total_impact} {result.impact_unit}")
        lines.append(f"- Method: {result.method_name}")
        lines.append(f"- Result class: {validity.get('result_class')}")
    lines.append(f"- Can be used as final LCA: {validity.get('can_be_used_as_final_lca')}")
    lines.append(f"- Unresolved required rows: {validity.get('unresolved_required_count')}")
    lines.append("")
    lines.append("## Row Audit")
    lines.append("| Row | Flow | Role | Final status | Provider / route | Reason | Contribution |")
    lines.append("|---|---|---|---|---|---|---:|")
    for row in row_audit:
        provider = row.get("accepted_candidate") or row.get("materialized_exchange_type") or ""
        contrib = row.get("contribution_value")
        contrib_text = "" if contrib is None else f"{float(contrib):.6g}"
        lines.append(
            "| {record_id} | {flow_name} | {chosen_role} | {final_status} | {provider} | {reason} | {contrib} |".format(
                record_id=_md(row.get("record_id")),
                flow_name=_md(row.get("flow_name")),
                chosen_role=_md(row.get("chosen_role")),
                final_status=_md(row.get("final_status")),
                provider=_md(provider),
                reason=_md(row.get("decision_reason")),
                contrib=contrib_text,
            )
        )
    lines.append("")
    lines.append("## Policy")
    lines.append("- Baseline rows are first interpreted as LCA calculation roles; only provider-route rows enter database retrieval.")
    lines.append("- Final LCIA consumes only computability decisions; rejected candidates are not materialized.")
    lines.append("- YAML/source-alignment config is optional and only constrains benchmark/source-faithful runs.")
    return "\n".join(lines) + "\n"


def validity_from_decisions(decisions: list[ComputabilityDecision], result: LCAResult | None) -> dict[str, Any]:
    unresolved = [d for d in decisions if d.blocking]
    nonblocking_gaps = [d for d in decisions if d.final_status == DECISION_UNRESOLVED_NONBLOCKING]
    external = [d for d in decisions if d.final_status == DECISION_INCLUDED_EXTERNAL_FACTOR]
    reviewed_provider = [
        d
        for d in decisions
        if d.final_status == DECISION_INCLUDED_BW2_PROVIDER and d.review_required
    ]
    can_final = not unresolved
    if unresolved:
        result_class = "diagnostic_incomplete_inventory"
    elif external:
        result_class = "screening_lca_with_external_factor"
    elif nonblocking_gaps:
        result_class = "screening_lca_with_data_gap"
    elif reviewed_provider:
        result_class = "screening_lca_with_proxy"
    else:
        result_class = "final_lca"
    return {
        "schema_version": "lci_first_baseline_validity_v1",
        "result_class": result_class,
        "can_be_used_as_final_lca": can_final,
        "can_report_final_lca": can_final,
        "unresolved_required_count": len(unresolved),
        "unresolved_record_ids": [d.record_id for d in unresolved],
        "nonblocking_data_gap_count": len(nonblocking_gaps),
        "nonblocking_data_gap_record_ids": [d.record_id for d in nonblocking_gaps],
        "reviewed_provider_count": len(reviewed_provider),
        "reviewed_provider_record_ids": [d.record_id for d in reviewed_provider],
        "external_factor_count": len(external),
        "total_impact": result.total_impact if result else None,
        "impact_unit": result.impact_unit if result else None,
    }


def _contribution_by_id(result: LCAResult | None) -> dict[str, dict[str, Any]]:
    if result is None:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for item in result.flow_contributions:
        rid = str((item.metadata or {}).get("record_id") or "")
        if rid:
            out[rid] = {
                "contribution_value": item.contribution_value,
                "contribution_share": item.contribution_share,
            }
    return out


def _md(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ").strip()

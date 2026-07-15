from __future__ import annotations


def build_process_context_pack(record, structured_lci) -> dict:
    records = list(getattr(structured_lci, "records", []) or [])
    stage = str(getattr(record, "stage", "") or "")
    process_name = str(getattr(record, "process_name", "") or "")

    same_stage = [r for r in records if str(getattr(r, "stage", "") or "") == stage]
    stage_flows = [str(getattr(r, "flow_name", "") or "") for r in same_stage]

    stage_order = []
    for r in records:
        s = str(getattr(r, "stage", "") or "")
        if s and s not in stage_order:
            stage_order.append(s)

    upstream_stage = None
    downstream_stage = None
    if stage in stage_order:
        idx = stage_order.index(stage)
        if idx > 0:
            upstream_stage = stage_order[idx - 1]
        if idx + 1 < len(stage_order):
            downstream_stage = stage_order[idx + 1]

    return {
        "product_name": str(getattr(structured_lci, "product_name", "") or ""),
        "functional_unit": str(getattr(structured_lci, "functional_unit", "") or ""),
        "system_boundary": str(getattr(structured_lci, "system_boundary", "") or ""),
        "record_id": str(getattr(record, "record_id", "") or ""),
        "stage": stage,
        "process_name": process_name,
        "flow_name": str(getattr(record, "flow_name", "") or ""),
        "flow_type": str(getattr(record, "flow_type", "") or ""),
        "unit": str(getattr(record, "unit", "") or ""),
        "amount": getattr(record, "amount", None),
        "same_stage_flows": stage_flows[:20],
        "upstream_stage": upstream_stage,
        "downstream_stage": downstream_stage,
    }

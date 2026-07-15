from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.input_processing.schema import LCIRecord, StructuredLCI
from src.lca_backend.lca_runner import LCAConfig, LCARunner


BACKGROUND_DB = "ecoinvent-3.9.1-cutoff"
IMPACT_METHOD = ("IPCC 2021", "climate change", "global warming potential (GWP100)")
BRIGHTWAY_PROJECT = "llm_lca_bw2_clean"
FOREGROUND_DB = "llm_lca_foreground"
CONTRIBUTION_DB = "llm_lca_foreground_contribution"


# ---------------------------------------------------------------------
# Generic optimization intervention factor support
# ---------------------------------------------------------------------
def _find_optimization_intervention_factor(obj, _depth=0, _seen=None):
    """Find a generic amount/direct-emission intervention factor in a record-like object.

    This is intentionally flow-family agnostic. It does not know whether the
    record is electricity, gas, fertilizer, transport, or direct emission. It
    only honors the generic contract:
        optimization_intervention.factor
        optimization_intervention.intervention_factor
        intervention_factor
    """
    if _seen is None:
        _seen = set()

    if _depth > 6:
        return None

    if isinstance(obj, dict):
        oid = id(obj)
        if oid in _seen:
            return None
        _seen.add(oid)

        oi = obj.get("optimization_intervention")
        if isinstance(oi, dict):
            for k in ["factor", "intervention_factor"]:
                v = oi.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < float(v) <= 1:
                    return float(v)

        v = obj.get("intervention_factor")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < float(v) <= 1:
            return float(v)

        for key in [
            "metadata",
            "calculation_policy",
            "lifecycle_governance",
            "normalization_audit",
            "lci_sg",
            "raw_row",
            "context_pack",
            "resolution_result",
        ]:
            if key in obj:
                found = _find_optimization_intervention_factor(obj.get(key), _depth + 1, _seen)
                if found is not None:
                    return found

    elif isinstance(obj, list):
        oid = id(obj)
        if oid in _seen:
            return None
        _seen.add(oid)

        for item in obj[:20]:
            found = _find_optimization_intervention_factor(item, _depth + 1, _seen)
            if found is not None:
                return found

    return None


def _apply_optimization_intervention_factor_from_locals(local_vars, amount):
    """Apply intervention factor to final executable converted_amount.

    It is called immediately after converted_amount is computed. The function
    searches local record-like variables instead of assuming a specific variable
    name, so it remains robust across run_bundle.py internals.
    """
    if not isinstance(amount, (int, float)) or isinstance(amount, bool):
        return amount

    candidate_names = [
        "record",
        "rec",
        "row",
        "item",
        "flow",
        "flow_record",
        "exchange",
        "exchange_record",
        "r",
        "x",
        "metadata",
        "md",
    ]

    for name in candidate_names:
        obj = local_vars.get(name)
        factor = _find_optimization_intervention_factor(obj)
        if factor is not None:
            return float(amount) * factor

    # Fallback: scan a small number of local dicts.
    scanned = 0
    for obj in local_vars.values():
        if isinstance(obj, dict):
            factor = _find_optimization_intervention_factor(obj)
            scanned += 1
            if factor is not None:
                return float(amount) * factor
            if scanned >= 12:
                break

    return amount

def load_structured_lci_from_bundle(path: str | Path) -> StructuredLCI:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    s = payload["structured_lci"]
    structured_metadata = dict(s.get("metadata") or {})
    bundle_metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    if bundle_metadata:
        structured_metadata.setdefault("bundle_metadata", bundle_metadata)
        for key in [
            "source_alignment_audit",
            "system_boundary_audit",
            "source_allocation_contract_audit",
            "bw2_mapping_migration",
        ]:
            if isinstance(bundle_metadata.get(key), dict):
                structured_metadata.setdefault(key, bundle_metadata[key])

    records: list[LCIRecord] = []
    for r in s["records"]:
        records.append(
            LCIRecord(
                record_id=r["record_id"],
                stage=r["stage"],
                flow_name=r["flow_name"],
                flow_type=r["flow_type"],
                direction=r["direction"],
                amount=float(r["amount"]),
                unit=r["unit"],
                process_name=r["process_name"],
                metadata=r.get("metadata", {}),
            )
        )

    return StructuredLCI(
        product_name=s["product_name"],
        functional_unit=s["functional_unit"],
        system_boundary=s["system_boundary"],
        records=records,
        metadata=structured_metadata,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", default="pipeline_result_bundle.json")
    parser.add_argument("--output", default="bw2_phase_result.json")
    parser.add_argument("--project", default=BRIGHTWAY_PROJECT)
    parser.add_argument("--database", default=BACKGROUND_DB)
    parser.add_argument("--foreground-db", default=FOREGROUND_DB)
    parser.add_argument("--contribution-db", default=CONTRIBUTION_DB)
    parser.add_argument(
        "--allow-provider-fallback",
        action="store_true",
        help="Debug only: allow name/reference fallback when mapped_candidate_id lookup fails. Default is strict exact provider id matching.",
    )
    parser.add_argument(
        "--impact-method-json",
        default="",
        help="JSON array Brightway LCIA method tuple. Defaults to IPCC 2021 GWP100.",
    )
    parser.add_argument(
        "--source-lcia-method-resolution",
        default="",
        help="Optional JSON audit for source-aligned LCIA method selection.",
    )
    args = parser.parse_args()

    structured = load_structured_lci_from_bundle(args.bundle)
    impact_method = IMPACT_METHOD
    if args.impact_method_json:
        parsed = json.loads(args.impact_method_json)
        if not isinstance(parsed, list) or not parsed:
            raise SystemExit("--impact-method-json must be a non-empty JSON array")
        impact_method = tuple(str(x) for x in parsed)

    runner = LCARunner(
        LCAConfig(
            backend="brightway2",
            brightway_project=args.project,
            brightway_foreground_db=args.foreground_db,
            brightway_contribution_db=args.contribution_db,
            database_name=args.database,
            impact_method=impact_method,
            strict_provider_id_match=not args.allow_provider_fallback,
        )
    )

    result = runner.run_baseline(structured)
    result_dict = result.to_dict()
    if args.source_lcia_method_resolution:
        resolution = json.loads(args.source_lcia_method_resolution)
        if isinstance(resolution, dict):
            result_dict.setdefault("metadata", {})["source_lcia_method_resolution"] = resolution

    out_path = Path(args.output)
    out_path.write_text(json.dumps(result_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Baseline total impact:", result_dict["total_impact"])
    print("Stage contributions:", len(result_dict["stage_contributions"]))
    print("Flow contributions:", len(result_dict["flow_contributions"]))
    print("Provider audit records:", len(result_dict.get("metadata", {}).get("provider_audit", [])))
    print("Contribution mode:", result_dict.get("metadata", {}).get("contribution_audit", {}).get("method"))
    print("Saved to:", out_path)


if __name__ == "__main__":
    main()

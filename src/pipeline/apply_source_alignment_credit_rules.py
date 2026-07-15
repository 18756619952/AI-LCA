from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline.source_alignment_contract import apply_source_credit_rules_to_bundle


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, obj: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply source-alignment credit rules to a pipeline bundle before retrieval.")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--case-id", default="")
    ap.add_argument("--source-alignment-config", default="")
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--non-strict", action="store_true")
    args = ap.parse_args()

    bundle = load_json(args.bundle)
    out, audit = apply_source_credit_rules_to_bundle(
        bundle,
        case_id=args.case_id or None,
        config_path=args.source_alignment_config or None,
        project_root=args.project_root,
        strict=not args.non_strict,
    )

    write_json(args.output, out)
    write_json(args.report, audit)

    print("Source-alignment credit rule expansion complete")
    print("  output:", args.output)
    print("  report:", args.report)
    print("  status:", audit.get("status"))
    print("  rules_total:", audit.get("rules_total"))
    print("  generated_record_count:", audit.get("generated_record_count"))
    for r in audit.get("generated_records", []):
        print("  -", r.get("record_id"), "|", r.get("flow_name"), "|", r.get("amount"), r.get("unit"))

    if audit.get("status") in {"failed_no_credit_generated"}:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.source_alignment_adapter import preflight_source_alignment_config


def main() -> int:
    ap = argparse.ArgumentParser(description="Preflight source-alignment YAML executability before a baseline run.")
    ap.add_argument("--case-id", default="")
    ap.add_argument("--source-alignment-config", default="")
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--mode", choices=["strict", "screening", "ignore"], default="screening")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    report = preflight_source_alignment_config(
        case_id=args.case_id or None,
        config_path=args.source_alignment_config or None,
        project_root=args.project_root,
        mode=args.mode,
        output_path=args.output,
    )

    lint = report.get("executable_intent_lint") if isinstance(report.get("executable_intent_lint"), dict) else {}
    print("Source-alignment preflight complete")
    print("  output:", args.output)
    print("  status:", report.get("status"))
    print("  mode:", report.get("mode"))
    print("  source_faithfulness_status:", report.get("source_faithfulness_status"))
    print("  strict_failure:", report.get("strict_failure"))
    print("  executable_credit_rule_count:", lint.get("executable_credit_rule_count"))
    print("  prose_intent_findings:", lint.get("finding_count"))
    for f in (lint.get("findings") or [])[:8]:
        print("  -", f.get("severity"), "|", f.get("path"), "|", ",".join(f.get("intent_families") or []))

    return int(report.get("exit_code") or 0)


if __name__ == "__main__":
    raise SystemExit(main())

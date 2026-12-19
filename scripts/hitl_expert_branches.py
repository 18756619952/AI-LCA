#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hitl.expert_branches import run_expert_branches


def main() -> int:
    parser = argparse.ArgumentParser(description="Run independent HITL branches for each expert")
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--project", default="llm_lca_bw2_clean")
    parser.add_argument("--database", default="ecoinvent-3.9.1-cutoff")
    parser.add_argument("--model", default=None, help="model for optional external evidence search")
    parser.add_argument("--evidence-search", action="store_true", help="retrieve database candidates and web evidence before revision normalization; retain unverified source leads and downstream mapping-gap search")
    args = parser.parse_args()
    result = run_expert_branches(args.source_root, args.output_root, project=args.project, database=args.database, model=args.model, enable_evidence_search=args.evidence_search)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import argparse
import json
import os
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.llm.model_profiles import apply_llm_model_profile
from src.llm.token_usage_logger import install_openai_usage_logger
from src.optimization import run_optimization_stage
from src.runtime_settings import (
    FORMAL_HOTSPOT_COVERAGE_THRESHOLD,
    FORMAL_MAX_HOTSPOTS,
    FORMAL_MIN_HOTSPOTS,
    FORMAL_MODEL,
    apply_formal_runtime_env,
    effective_formal_runtime_settings,
)


def main() -> int:
    profile_parser = argparse.ArgumentParser(add_help=False)
    profile_parser.add_argument("--llm-profile", "--model-profile", dest="llm_profile", default=None)
    profile_args, _ = profile_parser.parse_known_args()
    apply_formal_runtime_env(os.environ, force_model=not bool(profile_args.llm_profile))
    profile_status = apply_llm_model_profile(profile_args.llm_profile, force=True)

    ap = argparse.ArgumentParser(description="Run baseline-driven scenario optimization.")
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--source-full-pipeline", required=True)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--run-label", default=None)
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", FORMAL_MODEL))
    ap.add_argument("--max-hotspots", type=int, default=FORMAL_MAX_HOTSPOTS)
    ap.add_argument("--hotspot-coverage-threshold", type=float, default=FORMAL_HOTSPOT_COVERAGE_THRESHOLD)
    ap.add_argument("--min-hotspots", type=int, default=FORMAL_MIN_HOTSPOTS)
    ap.add_argument("--project", default=os.environ.get("LLM_LCA_BW2_PROJECT") or os.environ.get("BW2_PROJECT") or "llm_lca_bw2_clean")
    ap.add_argument("--database", default=os.environ.get("LLM_LCA_BW2_DATABASE") or "")
    ap.add_argument("--llm-profile", "--model-profile", dest="llm_profile", default=profile_args.llm_profile)
    ap.add_argument("--no-llm", action="store_true", help="Disable LLM scenario augmentation and use deterministic scenario design only.")
    ap.add_argument("--scenario-doc", default=None, help="Reuse an existing optimization_scenarios.json instead of calling the planner.")
    args = ap.parse_args()
    if args.llm_profile:
        profile_status = apply_llm_model_profile(args.llm_profile, force=True)
    os.environ["OPENAI_MODEL"] = args.model
    if args.llm_profile:
        os.environ["LLM_MODEL_PROFILE"] = args.llm_profile
        os.environ["OPENAI_MODEL_PROFILE"] = args.llm_profile

    repo = Path.cwd()
    run_label = args.run_label or f"optimization_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = Path(args.output_dir) if args.output_dir else Path(
        f"artifacts/optimization/full_pipeline/{args.case_id}_{run_label}"
    )
    os.environ["LLM_LCA_CASE_ID"] = args.case_id
    os.environ["LLM_LCA_RUN_LABEL"] = run_label
    os.environ.setdefault("LLM_LCA_TOKEN_USAGE_DIR", str(repo / "artifacts" / "llm_usage"))
    install_openai_usage_logger()

    print("=== BASELINE-DRIVEN OPTIMIZATION ===")
    print(json.dumps({
        "case_id": args.case_id,
        "source_full_pipeline": args.source_full_pipeline,
        "output_dir": str(output_dir),
        "run_label": run_label,
        "model": args.model,
        "project": args.project,
        "database": args.database,
        "llm_profile": profile_status,
        "use_llm": not args.no_llm,
        "scenario_doc": args.scenario_doc,
        "hotspot_coverage_threshold": args.hotspot_coverage_threshold,
        "min_hotspots": args.min_hotspots,
        "max_hotspots": args.max_hotspots,
        "formal_runtime_settings": effective_formal_runtime_settings(os.environ),
    }, ensure_ascii=False, indent=2))

    audit = run_optimization_stage(
        repo=repo,
        case_id=args.case_id,
        source_full_pipeline=Path(args.source_full_pipeline),
        output_dir=output_dir,
        run_label=run_label,
        model=args.model,
        max_hotspots=args.max_hotspots,
        hotspot_coverage_threshold=args.hotspot_coverage_threshold,
        min_hotspots=args.min_hotspots,
        project=args.project or None,
        database=args.database or None,
        use_llm=not args.no_llm,
        scenario_doc_path=Path(args.scenario_doc) if args.scenario_doc else None,
    )
    print(json.dumps({
        "status": audit.get("status"),
        "output_dir": audit.get("output_dir"),
        "outputs": audit.get("outputs"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

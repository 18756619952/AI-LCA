#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import BaselineEngine, BaselineRunConfig
from src.llm.model_profiles import apply_llm_model_profile
from src.llm.openai_compatible_client import detect_openai_compatible_config, redact_config
from src.llm.token_usage_logger import install_openai_usage_logger
from src.runtime_settings import apply_formal_runtime_env, effective_formal_runtime_settings


def main() -> int:
    profile_parser = argparse.ArgumentParser(add_help=False)
    profile_parser.add_argument("--llm-profile", "--model-profile", dest="llm_profile", default=None)
    profile_args, _ = profile_parser.parse_known_args()
    apply_formal_runtime_env(os.environ, force_model=not bool(profile_args.llm_profile), baseline_search_enabled=False)

    parser = argparse.ArgumentParser(description="Run the generic LCI-first baseline stage.")
    parser.add_argument("--input", "--input-file", dest="input_path", required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--case-id", default="")
    parser.add_argument("--input-kind", default="csv")
    parser.add_argument("--product-name", default="")
    parser.add_argument("--functional-unit", default="")
    parser.add_argument("--system-boundary", default="")
    parser.add_argument("--target-metric", default="")
    parser.add_argument("--target-location", default="")
    parser.add_argument("--location-fallback", default="RoW,GLO")
    parser.add_argument("--project", default=os.environ.get("LLM_LCA_BW2_PROJECT") or os.environ.get("BW2_PROJECT") or "llm_lca_bw2_clean")
    parser.add_argument("--database", default=os.environ.get("LLM_LCA_BW2_DATABASE") or "ecoinvent-3.9.1-cutoff")
    parser.add_argument("--source-alignment-config", default="")
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--use-llm-query-expansion", action="store_true")
    parser.add_argument("--llm-profile", "--model-profile", dest="llm_profile", default=None)
    parser.add_argument("--enable-search", action="store_true")
    parser.add_argument("--governance-mode", choices=["strict", "diagnostic"], default="strict")
    parser.add_argument("--output-root", default="artifacts/baseline/full_pipeline")
    parser.add_argument("--legacy-artifact-root", default="artifacts")
    parser.add_argument("--legacy-baseline", action="store_true", help="Run the archived legacy baseline core instead of the LCI-first engine.")
    args, unknown = parser.parse_known_args()
    apply_formal_runtime_env(os.environ, force_model=not bool(args.llm_profile), baseline_search_enabled=bool(args.enable_search))

    if args.input_kind.lower() not in {"csv", "lci_csv", "table"}:
        raise SystemExit(f"Unsupported input kind for LCI-first baseline: {args.input_kind}")

    if args.legacy_baseline:
        legacy = ROOT / "run_baseline_core_without_contract.py"
        return os.spawnv(os.P_WAIT, sys.executable, [sys.executable, str(legacy), *sys.argv[1:]])

    if unknown:
        print("LCI-first baseline ignored legacy-only arguments:", " ".join(unknown))

    profile_status = apply_llm_model_profile(args.llm_profile, force=True)
    os.environ["LLM_LCA_CASE_ID"] = args.case_id or args.run_tag
    os.environ["LLM_LCA_RUN_LABEL"] = args.run_tag
    os.environ.setdefault("LLM_LCA_TOKEN_USAGE_DIR", str(ROOT / "artifacts" / "llm_usage"))
    install_openai_usage_logger()
    if profile_status.get("applied") and not profile_status.get("api_key_available"):
        print(
            json.dumps(
                {
                    "status": "llm_profile_applied_without_api_key",
                    "profile": profile_status.get("profile"),
                    "message": (
                        "LLM model profile was applied, but none of its configured "
                        "API key environment variables are present."
                    ),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )

    if (args.use_llm or args.use_llm_query_expansion) and not _allow_missing_llm_config():
        llm_config = detect_openai_compatible_config()
        if not llm_config.usable:
            print(
                json.dumps(
                    {
                        "status": "llm_config_missing",
                        "message": (
                            "Baseline was launched with LLM enabled, but no usable "
                            "OpenAI-compatible LLM configuration was found. Refusing "
                            "to continue with deterministic fallback."
                        ),
                        "missing": llm_config.missing,
                        "config": redact_config(llm_config),
                        "formal_runtime_settings": effective_formal_runtime_settings(os.environ),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 2

    fallback = [x.strip() for x in str(args.location_fallback or "").split(",") if x.strip()]
    cfg = BaselineRunConfig(
        input_path=args.input_path,
        run_tag=args.run_tag,
        case_id=args.case_id or args.run_tag,
        product_name=args.product_name,
        functional_unit=args.functional_unit,
        system_boundary=args.system_boundary,
        target_metric=args.target_metric,
        target_location=args.target_location,
        location_fallback=fallback or ["RoW", "GLO"],
        project=args.project,
        database=args.database,
        source_alignment_config=args.source_alignment_config,
        use_llm=args.use_llm,
        use_llm_query_expansion=args.use_llm_query_expansion,
        enable_search=args.enable_search,
        output_root=args.output_root,
        legacy_artifact_root=args.legacy_artifact_root,
    )
    summary = BaselineEngine(cfg).run()
    summary.setdefault("formal_runtime_settings", effective_formal_runtime_settings(os.environ))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.governance_mode == "strict" and not summary.get("can_be_used_as_final_lca"):
        return 2
    return 0


def _allow_missing_llm_config() -> bool:
    return str(os.environ.get("BASELINE_ALLOW_MISSING_LLM_CONFIG") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }


if __name__ == "__main__":
    raise SystemExit(main())

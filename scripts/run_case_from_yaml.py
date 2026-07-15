#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.llm.model_profiles import apply_llm_model_profile
from src.runtime_settings import (
    FORMAL_HOTSPOT_COVERAGE_THRESHOLD,
    FORMAL_MAX_HOTSPOTS,
    FORMAL_MIN_HOTSPOTS,
    FORMAL_MODEL,
    apply_formal_runtime_env,
    effective_formal_runtime_settings,
)

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - normal runtime includes PyYAML
    yaml = None


def load_yaml(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise SystemExit("PyYAML is required. Install with: pip install pyyaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"YAML root must be a mapping: {path}")
    return data


def read_case_id(config_path: Path) -> str:
    data = load_yaml(config_path)
    runtime = data.get("runtime_config") if isinstance(data.get("runtime_config"), dict) else {}
    benchmark = data.get("benchmark_case") if isinstance(data.get("benchmark_case"), dict) else {}
    return str(
        runtime.get("case_id")
        or benchmark.get("case_id")
        or data.get("case_id")
        or data.get("experiment_name")
        or config_path.stem
    )


def main() -> int:
    profile_parser = argparse.ArgumentParser(add_help=False)
    profile_parser.add_argument("--llm-profile", "--model-profile", dest="llm_profile", default=None)
    profile_args, _ = profile_parser.parse_known_args()
    apply_formal_runtime_env(os.environ, force_model=not bool(profile_args.llm_profile), baseline_search_enabled=False)
    profile_status = apply_llm_model_profile(profile_args.llm_profile, force=True)

    parser = argparse.ArgumentParser(
        description=(
            "Run one case from benchmark YAML via the canonical baseline + "
            "baseline-driven scenario optimization pipeline."
        )
    )
    parser.add_argument("config", help="Benchmark YAML config.")
    parser.add_argument("--run-label", default="integrated")
    parser.add_argument("--project", default=os.environ.get("LLM_LCA_BW2_PROJECT") or "llm_lca_bw2_clean")
    parser.add_argument("--database", default=os.environ.get("LLM_LCA_BW2_DATABASE") or "ecoinvent-3.9.1-cutoff")
    parser.add_argument("--model", "--llm-model", dest="model", default=None)
    parser.add_argument("--llm-profile", "--model-profile", dest="llm_profile", default=profile_args.llm_profile)
    parser.add_argument("--max-hotspots", "--top-n", dest="max_hotspots", type=int, default=FORMAL_MAX_HOTSPOTS)
    parser.add_argument("--hotspot-coverage-threshold", type=float, default=FORMAL_HOTSPOT_COVERAGE_THRESHOLD)
    parser.add_argument("--min-hotspots", type=int, default=FORMAL_MIN_HOTSPOTS)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=int(os.environ.get("OPTIMIZATION_EVIDENCE_CHUNK_SIZE", "2")),
    )
    parser.add_argument("--dry-run", action="store_true")

    # Kept for command-line compatibility with older YAML runner invocations.
    # They are now either handled by YAML config or ignored by the optimization entrypoint.
    parser.add_argument("--review-scope", default=None)
    parser.add_argument("--min-contribution-share", default=None)
    parser.add_argument("--amount-scenario-prefix", default=None)
    parser.add_argument("--amount-output-subdir", default=None)
    parser.add_argument("--min-reduction-pct", default=None)
    parser.add_argument("--sde-enabled-provider-families", default=None)
    parser.add_argument("--combine-provider-family", default=None)
    parser.add_argument("--no-llm-baseline", action="store_true")
    parser.add_argument("--no-llm-query-expansion", action="store_true")
    parser.add_argument("--no-strategy-llm", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")

    args, unknown = parser.parse_known_args()
    apply_formal_runtime_env(os.environ, force_model=not bool(args.llm_profile), baseline_search_enabled=False)
    if args.llm_profile:
        os.environ["LLM_MODEL_PROFILE"] = args.llm_profile
        os.environ["OPENAI_MODEL_PROFILE"] = args.llm_profile
        profile_status = apply_llm_model_profile(args.llm_profile, force=True)
    args.model = args.model or os.environ.get("OPENAI_MODEL") or FORMAL_MODEL
    os.environ["OPENAI_MODEL"] = args.model
    if unknown:
        raise SystemExit("Unknown arguments for YAML runner: " + " ".join(unknown))

    config_path = Path(args.config)
    if not config_path.exists():
        raise SystemExit(f"Config file not found: {config_path}")

    cmd = [
        sys.executable,
        "-u",
        "scripts/run_full_llm_lca_optimization_pipeline.py",
        "--config",
        str(config_path),
        "--run-label",
        args.run_label,
        "--project",
        args.project,
        "--database",
        args.database,
        "--model",
        args.model,
        "--chunk-size",
        str(args.chunk_size),
    ]
    if args.llm_profile:
        cmd.extend(["--llm-profile", args.llm_profile])
    cmd.extend(["--max-hotspots", str(args.max_hotspots)])
    cmd.extend(["--hotspot-coverage-threshold", str(args.hotspot_coverage_threshold)])
    cmd.extend(["--min-hotspots", str(args.min_hotspots)])
    if not args.no_llm_baseline:
        cmd.append("--use-llm-baseline")
    if not args.no_llm_query_expansion:
        cmd.append("--use-llm-query-expansion")
    if args.baseline_only:
        cmd.append("--baseline-only")

    case_id = read_case_id(config_path)
    out_dir = Path("artifacts/case_runs") / f"{case_id}_{args.run_label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    expanded_path = out_dir / "expanded_command.sh"
    expanded_path.write_text(
        " ".join("'" + part.replace("'", "'\\''") + "'" for part in cmd) + "\n",
        encoding="utf-8",
    )

    print("=== N57 YAML CASE RUNNER ===")
    print(
        json.dumps(
            {
                "case_id": case_id,
                "run_label": args.run_label,
                "backend": "baseline_plus_optimization",
                "config": str(config_path),
                "expanded_command": str(expanded_path),
                "dry_run": args.dry_run,
                "llm_profile": profile_status,
                "formal_runtime_settings": effective_formal_runtime_settings(os.environ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if args.no_strategy_llm:
        print(
            "Warning: --no-strategy-llm is accepted for command-line compatibility "
            "but is not applied by this YAML runner. Use the optimization stage "
            "entrypoint directly for a diagnostic non-LLM optimization run."
        )

    if args.dry_run:
        print("\nExpanded command:")
        print(" ".join(cmd))
        return 0

    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())

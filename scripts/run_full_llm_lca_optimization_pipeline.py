#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import argparse
import json
import os
import shutil
import shlex
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.llm.model_profiles import apply_llm_model_profile
from src.llm.token_usage_logger import install_openai_usage_logger
from src.optimization.baseline import sha256_file
from src.optimization.reporting import refresh_paper_audit_runtime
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
except Exception:  # pragma: no cover - dependency is present in normal runtime
    yaml = None


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def first_existing(paths: list[Path], label: str) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise SystemExit(f"Could not find required {label}. Tried:\n" + "\n".join(str(p) for p in paths))


def find_baseline_artifacts(tag: str) -> dict[str, str]:
    mapping = first_existing(
        [Path(f"artifacts/mapping/mapping_{tag}_bw2ready_conversion_annotated.json")],
        "mapping",
    )
    bundle = first_existing(
        [
            Path(f"artifacts/mapping/bw2_ready_bundle_{tag}_auditfixed.json"),
            Path(f"artifacts/mapping/bw2_ready_bundle_{tag}.json"),
        ],
        "BW2-ready bundle",
    )
    result = first_existing(
        [
            Path(f"artifacts/results/bw2_result_{tag}_auditfixed.json"),
            Path(f"artifacts/results/bw2_result_{tag}.json"),
        ],
        "baseline BW2 result",
    )
    return {"mapping": str(mapping), "base_bundle": str(bundle), "baseline_result": str(result)}


def run_cmd(
    cmd: list[str],
    log_path: Path,
    *,
    step_name: str = "",
    allow_failure: bool = False,
) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd()) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    print("=" * 100, flush=True)
    if step_name:
        print(step_name, flush=True)
        print("=" * 100, flush=True)
    print(f"log: {log_path}", flush=True)
    print("command: " + " ".join(shlex.quote(part) for part in cmd), flush=True)
    print("-" * 100, flush=True)
    tail = ""
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=Path.cwd(),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_f.write(line)
            log_f.flush()
            tail = (tail + line)[-4000:]
        returncode = proc.wait()
    if returncode != 0 and not allow_failure:
        raise SystemExit(f"Command failed with return code {returncode}. See {log_path}")
    print("=" * 100, flush=True)
    if step_name:
        print(f"[{'DONE' if returncode == 0 else 'STOPPED'}] {step_name}", flush=True)
    print(f"elapsed_seconds: {round(time.time() - started, 3)}", flush=True)
    print(f"log: {log_path}", flush=True)
    print("=" * 100, flush=True)
    return {
        "cmd": cmd,
        "returncode": returncode,
        "log_path": str(log_path),
        "elapsed_seconds": round(time.time() - started, 3),
        "stdout_tail": tail,
    }


def _load_yaml_config(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    if yaml is None:
        raise SystemExit("PyYAML is required for --config but is not installed.")
    p = Path(config_path)
    if not p.exists():
        raise SystemExit(f"Config file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config file must contain a YAML mapping: {p}")
    data["_config_path"] = str(p)
    return data


def _pipeline_tokens(config: dict[str, Any]) -> list[str]:
    cmd = str(config.get("pipeline_command") or "")
    if not cmd.strip():
        return []
    try:
        return shlex.split(cmd)
    except ValueError:
        return []


def _option_from_tokens(tokens: list[str], name: str) -> str:
    try:
        idx = tokens.index(name)
    except ValueError:
        return ""
    if idx + 1 >= len(tokens):
        return ""
    return tokens[idx + 1]


def _flag_in_tokens(tokens: list[str], name: str) -> bool:
    return name in tokens


def _arg_present(argv: list[str], name: str) -> bool:
    return any(arg == name or arg.startswith(f"{name}=") for arg in argv)


def _first_nonempty(*values: Any) -> str:
    for v in values:
        if v is None:
            continue
        if isinstance(v, list):
            if v:
                return ",".join(str(item) for item in v)
            continue
        text = str(v)
        if text:
            return text
    return ""


def apply_config_defaults(args: argparse.Namespace, config: dict[str, Any]) -> list[str]:
    if not config:
        return []
    bench = config.get("benchmark_case") if isinstance(config.get("benchmark_case"), dict) else {}
    runtime = config.get("runtime_config") if isinstance(config.get("runtime_config"), dict) else {}
    geography = config.get("geography") if isinstance(config.get("geography"), dict) else {}
    tokens = _pipeline_tokens(config)
    config_path = str(config.get("_config_path") or "")

    defaults = {
        "case_id": _first_nonempty(runtime.get("case_id"), bench.get("case_id"), config.get("experiment_name")),
        "baseline_run_tag": _first_nonempty(runtime.get("baseline_run_tag"), runtime.get("run_tag"), _option_from_tokens(tokens, "--run-tag")),
        "input_file": _first_nonempty(runtime.get("input_file"), bench.get("input_file")),
        "input_kind": _first_nonempty(runtime.get("input_kind"), bench.get("input_kind")),
        "product_name": _first_nonempty(runtime.get("product_name"), bench.get("product_name")),
        "functional_unit": _first_nonempty(runtime.get("functional_unit"), bench.get("functional_unit")),
        "system_boundary": _first_nonempty(runtime.get("system_boundary"), bench.get("system_boundary")),
        "target_location": _first_nonempty(runtime.get("target_location"), bench.get("target_location"), geography.get("target_location")),
        "location_fallback": _first_nonempty(runtime.get("location_fallbacks"), geography.get("location_fallbacks")),
        "project": _first_nonempty(runtime.get("project"), _option_from_tokens(tokens, "--project")),
        "database": _first_nonempty(runtime.get("database"), _option_from_tokens(tokens, "--database")),
    }
    for key, value in defaults.items():
        if value and not getattr(args, key):
            setattr(args, key, value)

    if not args.use_llm_baseline and _flag_in_tokens(tokens, "--use-llm-baseline"):
        args.use_llm_baseline = True
    if not args.use_llm_query_expansion and _flag_in_tokens(tokens, "--use-llm-query-expansion"):
        args.use_llm_query_expansion = True

    extra: list[str] = []
    source_alignment_config = _first_nonempty(
        runtime.get("source_alignment_config"),
        _option_from_tokens(tokens, "--source-alignment-config"),
        config_path,
    )
    if source_alignment_config:
        extra.extend(["--source-alignment-config", source_alignment_config])
    coproduct_method = _first_nonempty(runtime.get("coproduct_method"), _option_from_tokens(tokens, "--coproduct-method"))
    if coproduct_method:
        extra.extend(["--coproduct-method", coproduct_method])
    apply_coproduct_allocation = runtime.get("apply_coproduct_allocation")
    if apply_coproduct_allocation is False or _flag_in_tokens(tokens, "--no-coproduct-allocation"):
        extra.append("--no-coproduct-allocation")
    return extra


def append_if_missing(args: list[str], extra: list[str]) -> list[str]:
    merged = list(args)
    i = 0
    while i < len(extra):
        item = extra[i]
        if item.startswith("--"):
            has_value = i + 1 < len(extra) and not extra[i + 1].startswith("--")
            if item in merged:
                i += 2 if has_value else 1
                continue
            merged.append(item)
            if has_value:
                merged.append(extra[i + 1])
                i += 2
            else:
                i += 1
        else:
            merged.append(item)
            i += 1
    return merged


def prepare_optimization_baseline_source(
    *,
    args: argparse.Namespace,
    case_id: str,
    run_label: str,
    baseline_artifacts: dict[str, str],
) -> Path:
    source_dir = Path("artifacts/optimization/full_pipeline") / f"{case_id}_{run_label}_baseline_source"
    if source_dir.exists():
        shutil.rmtree(source_dir)
    (source_dir / "00_inputs").mkdir(parents=True, exist_ok=True)
    (source_dir / "00_baseline_snapshot").mkdir(parents=True, exist_ok=True)

    context = {
        "schema_version": "baseline_driven_optimization_source_context_v1",
        "created_at": now(),
        "case_id": case_id,
        "run_label": run_label,
        "product_name": args.product_name,
        "functional_unit": args.functional_unit,
        "system_boundary": args.system_boundary,
        "target_location": args.target_location,
        "baseline_artifacts": baseline_artifacts,
        "hotspot_selection_policy": {
            "policy": "cumulative_absolute_impact_share_threshold_with_min_and_max",
            "coverage_threshold": args.hotspot_coverage_threshold,
            "min_hotspots": args.min_hotspots,
            "max_hotspots": args.max_hotspots,
        },
        "policy": "Baseline snapshot is the only source of truth for the optimization engine.",
    }
    (source_dir / "00_inputs" / "optimization_baseline_source_context.json").write_text(
        json.dumps(context, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    copied: dict[str, Any] = {}
    for label, src_text in baseline_artifacts.items():
        src = Path(src_text)
        dst = source_dir / "00_baseline_snapshot" / src.name
        shutil.copy2(src, dst)
        copied[label] = {"source": str(src), "snapshot": str(dst), "sha256": sha256_file(dst)}
    baseline_summary = Path("artifacts/baseline/full_pipeline") / args.baseline_run_tag / "run_summary.json"
    if baseline_summary.exists():
        dst = source_dir / "00_baseline_snapshot" / "run_summary.json"
        shutil.copy2(baseline_summary, dst)
        copied["run_summary"] = {
            "source": str(baseline_summary),
            "snapshot": str(dst),
            "sha256": sha256_file(dst),
        }

    hotspot_doc = build_hotspot_attribution_from_baseline(
        source_dir,
        coverage_threshold=args.hotspot_coverage_threshold,
        min_hotspots=args.min_hotspots,
        max_hotspots=args.max_hotspots,
    )
    (source_dir / "01_hotspots").mkdir(parents=True, exist_ok=True)
    (source_dir / "01_hotspots" / "hotspot_attribution.json").write_text(
        json.dumps(hotspot_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return source_dir


def build_hotspot_attribution_from_baseline(
    source_dir: Path,
    *,
    coverage_threshold: float = 0.90,
    max_hotspots: int = 12,
    min_hotspots: int = 3,
) -> dict[str, Any]:
    result_paths = sorted((source_dir / "00_baseline_snapshot").glob("bw2_result_*.json"))
    if not result_paths:
        return {"schema_version": "baseline_hotspot_attribution_v1", "hotspots": []}
    result = json.loads(result_paths[0].read_text(encoding="utf-8"))
    hotspots = []
    for row in result.get("flow_contributions") or []:
        if not isinstance(row, dict):
            continue
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        rid = str(meta.get("record_id") or "").strip()
        if not rid:
            continue
        hotspots.append({
            "record_id": rid,
            "flow_name": row.get("name") or meta.get("raw_flow_name") or "",
            "impact": row.get("contribution_value"),
            "impact_share": row.get("contribution_share"),
            "provider_name": meta.get("provider_name") or "",
            "reference_product": meta.get("reference_product") or meta.get("provider_reference_product") or "",
            "location": meta.get("location") or meta.get("provider_location") or "",
        })
    hotspots.sort(key=lambda r: abs(float(r.get("impact_share") or 0)), reverse=True)
    selected, selection_audit = select_hotspots_by_coverage(
        hotspots,
        coverage_threshold=coverage_threshold,
        max_hotspots=max_hotspots,
        min_hotspots=min_hotspots,
    )
    return {
        "schema_version": "baseline_hotspot_attribution_v1",
        "hotspot_count": len(selected),
        "hotspot_selection": selection_audit,
        "hotspots": selected,
    }


def select_hotspots_by_coverage(
    hotspots: list[dict[str, Any]],
    *,
    coverage_threshold: float,
    max_hotspots: int,
    min_hotspots: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible = [
        row
        for row in hotspots
        if str(row.get("record_id") or "").strip()
        and abs(float(row.get("impact_share") or 0)) > 0
    ]
    max_count = max(1, int(max_hotspots or len(eligible) or 1))
    min_count = max(0, min(int(min_hotspots or 0), max_count))
    threshold = min(max(float(coverage_threshold or 0.90), 0.0), 1.0)
    selected: list[dict[str, Any]] = []
    cumulative = 0.0
    total_abs_share = sum(abs(float(row.get("impact_share") or 0)) for row in eligible)
    for row in eligible:
        if len(selected) >= max_count:
            break
        selected.append(row)
        cumulative += abs(float(row.get("impact_share") or 0))
        if len(selected) >= min_count and cumulative >= threshold:
            break
    return selected, {
        "policy": "cumulative_absolute_impact_share_threshold_with_min_and_max",
        "coverage_threshold": threshold,
        "min_hotspots": min_count,
        "max_hotspots": max_count,
        "available_hotspot_count": len(eligible),
        "selected_hotspot_count": len(selected),
        "selected_absolute_impact_share": cumulative,
        "available_absolute_impact_share": total_abs_share,
        "threshold_reached": cumulative >= threshold,
        "truncated_by_max_hotspots": bool(selected and len(selected) >= max_count and cumulative < threshold),
    }


def benchmark_validation_cmd(
    *,
    config_path: str | None,
    case_id: str,
    run_label: str,
    baseline_result: str,
) -> list[str] | None:
    if not config_path:
        return None
    return [
        sys.executable,
        "scripts/validate_benchmark_comparison.py",
        "--config",
        config_path,
        "--case-id",
        case_id,
        "--run-label",
        run_label,
        "--result",
        baseline_result,
    ]


def main() -> int:
    profile_parser = argparse.ArgumentParser(add_help=False)
    profile_parser.add_argument("--llm-profile", "--model-profile", dest="llm_profile", default=None)
    profile_args, _ = profile_parser.parse_known_args()
    apply_formal_runtime_env(os.environ, force_model=not bool(profile_args.llm_profile), baseline_search_enabled=False)
    profile_status = apply_llm_model_profile(profile_args.llm_profile, force=True)

    ap = argparse.ArgumentParser(
        description="Run baseline LCA and the baseline-driven scenario optimization stage."
    )
    ap.add_argument("--config", help="Benchmark YAML config. When provided, case/runtime defaults are read from it.")
    ap.add_argument("--case-id")
    ap.add_argument("--baseline-run-tag")
    ap.add_argument("--input-file")
    ap.add_argument("--input-kind")
    ap.add_argument("--product-name")
    ap.add_argument("--functional-unit")
    ap.add_argument("--system-boundary")
    ap.add_argument("--target-location")
    ap.add_argument("--location-fallback", default="")
    ap.add_argument("--project", default=os.environ.get("LLM_LCA_BW2_PROJECT") or os.environ.get("BW2_PROJECT") or "llm_lca_bw2_clean")
    ap.add_argument("--database", default=os.environ.get("LLM_LCA_BW2_DATABASE") or "")
    ap.add_argument("--run-label", default="integrated")
    ap.add_argument("--model", default=None)
    ap.add_argument("--llm-profile", "--model-profile", dest="llm_profile", default=profile_args.llm_profile)
    ap.add_argument("--max-hotspots", type=int, default=FORMAL_MAX_HOTSPOTS)
    ap.add_argument("--hotspot-coverage-threshold", type=float, default=FORMAL_HOTSPOT_COVERAGE_THRESHOLD)
    ap.add_argument("--min-hotspots", type=int, default=FORMAL_MIN_HOTSPOTS)
    ap.add_argument("--chunk-size", type=int, default=int(os.environ.get("OPTIMIZATION_EVIDENCE_CHUNK_SIZE", "2")))
    ap.add_argument("--use-llm-baseline", action="store_true")
    ap.add_argument("--use-llm-query-expansion", action="store_true")
    ap.add_argument(
        "--baseline-only",
        action="store_true",
        help="Run baseline and benchmark validation with the full YAML/default path, then stop before optimization.",
    )
    argv = sys.argv[1:]
    explicit_baseline_run_tag = _arg_present(argv, "--baseline-run-tag")
    args, unknown = ap.parse_known_args()
    apply_formal_runtime_env(os.environ, force_model=not bool(args.llm_profile), baseline_search_enabled=False)
    if args.llm_profile:
        os.environ["LLM_MODEL_PROFILE"] = args.llm_profile
        os.environ["OPENAI_MODEL_PROFILE"] = args.llm_profile
        profile_status = apply_llm_model_profile(args.llm_profile, force=True)
    args.model = args.model or os.environ.get("OPENAI_MODEL") or FORMAL_MODEL
    os.environ["OPENAI_MODEL"] = args.model
    config = _load_yaml_config(args.config)
    config_unknown = apply_config_defaults(args, config)
    unknown = append_if_missing(unknown, config_unknown)
    if not args.case_id and args.baseline_run_tag:
        args.case_id = args.baseline_run_tag
    if not args.baseline_run_tag and args.case_id:
        args.baseline_run_tag = args.case_id
    if args.case_id and not explicit_baseline_run_tag:
        args.baseline_run_tag = f"{args.case_id}_{args.run_label}"

    required_fields = [
        "case_id",
        "baseline_run_tag",
        "input_file",
        "input_kind",
        "product_name",
        "functional_unit",
        "system_boundary",
        "target_location",
    ]
    missing = [field for field in required_fields if not getattr(args, field)]
    if missing:
        raise SystemExit(
            "Missing required arguments after applying --config defaults: "
            + ", ".join(f"--{field.replace('_', '-')}" for field in missing)
        )

    started = time.time()
    run_label = args.run_label
    case_id = args.case_id
    os.environ["LLM_LCA_CASE_ID"] = case_id
    os.environ["LLM_LCA_RUN_LABEL"] = run_label
    os.environ.setdefault("LLM_LCA_TOKEN_USAGE_DIR", str(Path.cwd() / "artifacts" / "llm_usage"))
    install_openai_usage_logger()
    log_dir = Path("artifacts/optimization_v2/run_logs") / f"{case_id}_{run_label}"
    log_dir.mkdir(parents=True, exist_ok=True)

    baseline_cmd = [
        sys.executable,
        "run_baseline.py",
        "--run-tag",
        args.baseline_run_tag,
        "--input-file",
        args.input_file,
        "--input-kind",
        args.input_kind,
        "--product-name",
        args.product_name,
        "--functional-unit",
        args.functional_unit,
        "--system-boundary",
        args.system_boundary,
        "--target-location",
        args.target_location,
        "--location-fallback",
        args.location_fallback,
        "--case-id",
        case_id,
        "--project",
        args.project,
    ]
    if args.database:
        baseline_cmd.extend(["--database", args.database])
    if args.llm_profile:
        baseline_cmd.extend(["--llm-profile", args.llm_profile])
    if args.use_llm_baseline:
        baseline_cmd.append("--use-llm")
    if args.use_llm_query_expansion:
        baseline_cmd.append("--use-llm-query-expansion")
    baseline_cmd.extend(unknown)

    if args.use_llm_baseline:
        os.environ.setdefault("BASELINE_ENABLE_LLM_ROLE_REVIEW", "1")
        os.environ.setdefault("BASELINE_LLM_ROLE_REVIEW_ALL_ROWS", "1")

    steps = [
        {
            "name": "baseline",
            **run_cmd(
                baseline_cmd,
                log_dir / "baseline.log",
                step_name="[INTEGRATED STEP 1] Baseline LCA and mapping",
                allow_failure=True,
            ),
        }
    ]
    if steps[0]["returncode"] != 0:
        # Some literature benchmarks intentionally validate a partial foreground
        # metric such as direct process CO2. Preserve the baseline governance
        # failure for incomplete LCIA, but still emit that independent audit.
        validation_cmd = benchmark_validation_cmd(
            config_path=args.config,
            case_id=case_id,
            run_label=run_label,
            baseline_result=str(log_dir / "full_lcia_result_unavailable.json"),
        )
        if validation_cmd:
            steps.append(
                {
                    "name": "benchmark_validation",
                    **run_cmd(
                        validation_cmd,
                        log_dir / "benchmark_validation.log",
                        step_name="[INTEGRATED STEP 1b] Partial benchmark comparison validation",
                    ),
                }
            )
        output_dir = Path("artifacts/optimization/full_pipeline") / f"{case_id}_{run_label}"
        summary = {
            "schema_version": "full_llm_lca_optimization_pipeline_summary_v1",
            "created_at": now(),
            "case_id": case_id,
            "run_label": run_label,
            "status": "baseline_incomplete_optimization_not_run",
            "elapsed_seconds": round(time.time() - started, 3),
            "output_dir": str(output_dir),
            "llm_profile": profile_status,
            "formal_runtime_settings": effective_formal_runtime_settings(os.environ),
            "steps": steps,
            "policy": (
                "Baseline governance failure is preserved. Partial inventory benchmark validation "
                "may still be emitted when the YAML comparison contract explicitly supports it."
            ),
        }
        summary_path = output_dir / "07_report" / "full_pipeline_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return int(steps[0]["returncode"])

    baseline_artifacts = find_baseline_artifacts(args.baseline_run_tag)
    validation_cmd = benchmark_validation_cmd(
        config_path=args.config,
        case_id=case_id,
        run_label=run_label,
        baseline_result=baseline_artifacts["baseline_result"],
    )
    if validation_cmd:
        steps.append(
            {
                "name": "benchmark_validation",
                **run_cmd(
                    validation_cmd,
                    log_dir / "benchmark_validation.log",
                    step_name="[INTEGRATED STEP 1b] Benchmark comparison validation",
                ),
            }
        )
    if args.baseline_only:
        output_dir = Path("artifacts/optimization/full_pipeline") / f"{case_id}_{run_label}"
        summary = {
            "schema_version": "full_llm_lca_optimization_pipeline_summary_v1",
            "created_at": now(),
            "case_id": case_id,
            "run_label": run_label,
            "status": "baseline_only_ok",
            "elapsed_seconds": round(time.time() - started, 3),
            "output_dir": str(output_dir),
            "llm_profile": profile_status,
            "formal_runtime_settings": effective_formal_runtime_settings(os.environ),
            "hotspot_selection_policy": {
                "policy": "cumulative_absolute_impact_share_threshold_with_min_and_max",
                "coverage_threshold": args.hotspot_coverage_threshold,
                "min_hotspots": args.min_hotspots,
                "max_hotspots": args.max_hotspots,
            },
            "steps": steps,
            "policy": "Baseline-only gate run: optimization was intentionally not executed.",
        }
        summary_path = output_dir / "07_report" / "full_pipeline_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    source_dir = prepare_optimization_baseline_source(
        args=args,
        case_id=case_id,
        run_label=run_label,
        baseline_artifacts=baseline_artifacts,
    )

    output_dir = Path("artifacts/optimization/full_pipeline") / f"{case_id}_{run_label}"
    optimization_cmd = [
        sys.executable,
        "scripts/run_optimization_stage.py",
        "--case-id",
        case_id,
        "--source-full-pipeline",
        str(source_dir),
        "--output-dir",
        str(output_dir),
        "--run-label",
        run_label,
        "--model",
        args.model,
        "--max-hotspots",
        str(args.max_hotspots),
        "--hotspot-coverage-threshold",
        str(args.hotspot_coverage_threshold),
        "--min-hotspots",
        str(args.min_hotspots),
    ]
    if args.llm_profile:
        optimization_cmd.extend(["--llm-profile", args.llm_profile])
    if args.project:
        optimization_cmd.extend(["--project", args.project])
    if args.database:
        optimization_cmd.extend(["--database", args.database])
    steps.append(
        {
            "name": "optimization",
            **run_cmd(
                optimization_cmd,
                log_dir / "optimization.log",
                step_name="[INTEGRATED STEP 2] Baseline-Driven Scenario Optimization",
            ),
        }
    )

    summary = {
        "schema_version": "full_llm_lca_optimization_pipeline_summary_v1",
        "created_at": now(),
        "case_id": case_id,
        "run_label": run_label,
        "status": "ok",
        "elapsed_seconds": round(time.time() - started, 3),
        "baseline_source": str(source_dir),
        "output_dir": str(output_dir),
        "llm_profile": profile_status,
        "formal_runtime_settings": effective_formal_runtime_settings(os.environ),
        "hotspot_selection_policy": {
            "policy": "cumulative_absolute_impact_share_threshold_with_min_and_max",
            "coverage_threshold": args.hotspot_coverage_threshold,
            "min_hotspots": args.min_hotspots,
            "max_hotspots": args.max_hotspots,
        },
        "steps": steps,
        "policy": "Full pipeline public entrypoint delegates optimization only to src.optimization.",
    }
    summary_path = output_dir / "07_report" / "full_pipeline_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    refresh_status = refresh_paper_audit_runtime(output_dir)
    summary["paper_audit_refresh"] = refresh_status
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

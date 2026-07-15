from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional


def latest_path(paths):
    paths = [p for p in paths if p.exists()]
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def as_str(path: Optional[Path]) -> Optional[str]:
    return str(path) if path is not None else None


def find_latest_pipeline_dir(
    root: str = "artifacts/optimization/full_pipeline",
) -> Optional[Path]:

    root_path = Path(root)

    if not root_path.exists():
        return None

    candidates = [
        p for p in root_path.iterdir()
        if p.is_dir()
    ]

    return latest_path(candidates)


def discover_pipeline_artifacts(
    pipeline_dir: str | Path | None = None,
) -> Dict[str, Optional[str]]:

    if pipeline_dir is None:
        pipeline_path = find_latest_pipeline_dir()
    else:
        pipeline_path = Path(pipeline_dir)

    if pipeline_path is None or not pipeline_path.exists():
        return {
            "pipeline_dir": None,
            "status": "pipeline_dir_not_found",
        }

    hitl_dir = pipeline_path / "human_review"
    mixed_dir = pipeline_path / "mixed_optimization_package"

    final_summary = latest_path(
        list(pipeline_path.glob("final_optimization_summary_*.json"))
    )

    scenario_csv = latest_path(
        list(pipeline_path.glob("final_optimization_scenarios_*.csv"))
    )

    flow_csv = latest_path(
        list(pipeline_path.glob("final_optimization_flow_details_*.csv"))
    )

    cross_ranking = latest_path(
        list(pipeline_path.glob("cross_scenario_ranking_*.json"))
    )

    full_pipeline_summary = latest_path(
        list(pipeline_path.glob("full_pipeline_summary_*.json"))
    )

    mixed_comparison = latest_path(
        list(mixed_dir.glob("mixed_package_comparison_*.json"))
        if mixed_dir.exists()
        else []
    )

    mixed_result = latest_path(
        list(mixed_dir.glob("bw2_result_mixed_*.json"))
        if mixed_dir.exists()
        else []
    )

    mixed_bundle = latest_path(
        list(mixed_dir.glob("bw2_ready_bundle_mixed_*.json"))
        if mixed_dir.exists()
        else []
    )

    hitl_approved_summary = latest_path(
        list(hitl_dir.glob("final_approved_optimization_summary_full_*.json"))
        if hitl_dir.exists()
        else []
    )

    hitl_review_items = latest_path(
        list(hitl_dir.glob("final_approved_human_review_items_full_*.csv"))
        if hitl_dir.exists()
        else []
    )

    hitl_approved_only = latest_path(
        list(hitl_dir.glob("final_approved_optimization_scenarios_approved_only_full_*.csv"))
        if hitl_dir.exists()
        else []
    )

    human_review_queue = latest_path(
        list(hitl_dir.glob("human_review_queue_full_*.json"))
        if hitl_dir.exists()
        else []
    )

    human_decisions = latest_path(
        list(hitl_dir.glob("human_review_decisions_*.json"))
        if hitl_dir.exists()
        else []
    )

    return {
        "status": "ok",
        "pipeline_dir": as_str(pipeline_path),
        "full_pipeline_summary": as_str(full_pipeline_summary),
        "cross_scenario_ranking": as_str(cross_ranking),
        "final_summary": as_str(final_summary),
        "scenario_csv": as_str(scenario_csv),
        "flow_csv": as_str(flow_csv),
        "mixed_comparison": as_str(mixed_comparison),
        "mixed_result": as_str(mixed_result),
        "mixed_bundle": as_str(mixed_bundle),
        "hitl_approved_summary": as_str(hitl_approved_summary),
        "hitl_review_items": as_str(hitl_review_items),
        "hitl_approved_only": as_str(hitl_approved_only),
        "human_review_queue": as_str(human_review_queue),
        "human_decisions": as_str(human_decisions),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pipeline-dir",
        default=None,
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    args = parser.parse_args()

    artifacts = discover_pipeline_artifacts(
        pipeline_dir=args.pipeline_dir,
    )

    text = json.dumps(
        artifacts,
        indent=2,
        ensure_ascii=False,
    )

    print(text)

    if args.output:

        output = Path(args.output)

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output.write_text(
            text,
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

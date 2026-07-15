
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class StageSpec:
    stage_id: str
    stage_name: str
    script_path: str


STAGE_REGISTRY: List[StageSpec] = [

    StageSpec(
        stage_id="baseline",
        stage_name="Baseline LCA",
        script_path="scripts/run_baseline_stage.py",
    ),

    StageSpec(
        stage_id="provider_substitution",
        stage_name="Provider Substitution",
        script_path="scripts/run_provider_substitution_materialized_pipeline.py",
    ),

    StageSpec(
        stage_id="amount_intervention",
        stage_name="Amount Intervention",
        script_path="scripts/run_amount_intervention_targets_from_strategy_plan.py",
    ),

    StageSpec(
        stage_id="mixed_package",
        stage_name="Mixed Optimization Package",
        script_path="scripts/run_mixed_optimization_package.py",
    ),

    StageSpec(
        stage_id="hitl_governance",
        stage_name="HITL Governance",
        script_path="scripts/run_integrated_hitl_governance.py",
    ),
]


def validate_registry():

    missing = []

    for stage in STAGE_REGISTRY:

        if not Path(stage.script_path).exists():
            missing.append(stage.script_path)

    return missing

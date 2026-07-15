from __future__ import annotations

import subprocess
from pathlib import Path


class PipelineOrchestrator:

    def __init__(self, config: dict, ctx):
        self.config = config
        self.ctx = ctx

    def run(self) -> None:
        self.ctx.create_dirs()

        experiment_id = self.config["experiment_id"]

        cmd = [
            "python",
            "scripts/run_full_llm_lca_optimization_pipeline.py",
            "--baseline-run-tag",
            experiment_id,
            "--input-file",
            self.config["input"]["file"],
            "--input-kind",
            self.config["input"]["kind"],
            "--product-name",
            self.config["study"]["product_name"],
            "--functional-unit",
            self.config["study"]["functional_unit"],
            "--system-boundary",
            self.config["study"]["system_boundary"],
            "--target-location",
            self.config["study"]["target_location"],
            "--location-fallback",
            ",".join(self.config["study"]["location_fallback"]),
            "--project",
            self.config["execution"]["project"],
            "--database",
            self.config["execution"]["database"],
            "--use-llm-baseline",
            "--use-llm-query-expansion",
            "--run-label",
            "integrated",
        ]

        print("Running pipeline:")
        print(" ".join(cmd))

        subprocess.run(cmd, check=True)

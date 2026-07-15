from __future__ import annotations

from pathlib import Path


class ExperimentContext:

    def __init__(self, experiment_id: str):
        self.experiment_id = experiment_id

        self.root_dir = (
            Path("experiments/results") / experiment_id
        )

        self.input_dir = self.root_dir / "01_input"
        self.mapping_dir = self.root_dir / "02_mapping"
        self.baseline_dir = self.root_dir / "03_baseline"
        self.optimization_dir = self.root_dir / "04_optimization"
        self.mixed_dir = self.root_dir / "05_mixed"
        self.hitl_dir = self.root_dir / "06_hitl"
        self.final_dir = self.root_dir / "07_final"
        self.figure_dir = self.root_dir / "08_figures"
        self.table_dir = self.root_dir / "09_tables"
        self.freeze_dir = self.root_dir / "10_freeze"

    def create_dirs(self) -> None:
        for p in [
            self.root_dir,
            self.input_dir,
            self.mapping_dir,
            self.baseline_dir,
            self.optimization_dir,
            self.mixed_dir,
            self.hitl_dir,
            self.final_dir,
            self.figure_dir,
            self.table_dir,
            self.freeze_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)

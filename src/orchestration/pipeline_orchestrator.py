
from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from typing import List


@dataclass
class PipelineStage:
    name: str
    command: List[str]


class PipelineOrchestrator:

    def __init__(self, experiment_name: str):
        self.experiment_name = experiment_name

    def run_stage(self, stage: PipelineStage, idx: int, total: int):

        print()
        print('=' * 80)
        print(f'[Stage {idx}/{total}] {stage.name}')
        print('=' * 80)

        print('Command:')
        print(' '.join(stage.command))
        print()

        start = time.time()

        process = subprocess.Popen(
            stage.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )

        assert process.stdout is not None

        for line in process.stdout:
            print(line.rstrip())
            sys.stdout.flush()

        process.wait()

        elapsed = time.time() - start

        if process.returncode != 0:
            print()
            print(f'[FAILED] {stage.name}')
            print(f'Return code: {process.returncode}')
            print(f'Elapsed: {elapsed:.1f}s')
            raise RuntimeError(stage.name)

        print()
        print(f'[DONE] {stage.name}')
        print(f'Elapsed: {elapsed:.1f}s')

    def run(self, stages: List[PipelineStage]):

        total = len(stages)

        print()
        print('#' * 80)
        print(f'LLM-LCA Experiment: {self.experiment_name}')
        print(f'Total stages: {total}')
        print('#' * 80)

        overall_start = time.time()

        for idx, stage in enumerate(stages, start=1):
            self.run_stage(stage, idx, total)

        overall_elapsed = time.time() - overall_start

        print()
        print('#' * 80)
        print('PIPELINE FINISHED')
        print(f'Total elapsed: {overall_elapsed:.1f}s')
        print('#' * 80)

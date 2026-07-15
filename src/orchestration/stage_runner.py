
from __future__ import annotations

import subprocess
import sys
import time
from typing import List


def run_stage_command(
    stage_name: str,
    command: List[str],
):

    print()
    print("=" * 80)
    print(f"RUNNING STAGE: {stage_name}")
    print("=" * 80)

    print("COMMAND:")
    print(" ".join(command))
    print()

    start = time.time()

    process = subprocess.Popen(
        command,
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
        print(f"[FAILED] {stage_name}")
        print(f"Elapsed: {elapsed:.1f}s")

        raise RuntimeError(stage_name)

    print()
    print(f"[DONE] {stage_name}")
    print(f"Elapsed: {elapsed:.1f}s")

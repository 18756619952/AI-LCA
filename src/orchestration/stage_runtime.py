from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Dict, Any


def load_context(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_context(path: str, data: Dict[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_stage(
    *,
    stage_name: str,
    command: list[str],
    context_path: str,
    update_field: str | None = None,
    update_value: str | None = None,
):

    print()
    print("=" * 80)
    print(f"RUNNING STAGE: {stage_name}")
    print("=" * 80)

    print("COMMAND:")
    print(" ".join(command))

    start = time.time()

    process = subprocess.Popen(command)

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

    if update_field and update_value:

        ctx = load_context(context_path)

        ctx[update_field] = update_value

        save_context(context_path, ctx)

        print()
        print("Context updated:")
        print(update_field)
        print(update_value)

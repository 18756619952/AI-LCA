#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from src.runtime_settings import apply_formal_runtime_env


def _arg_value(args: list[str], name: str, default: str | None = None) -> str | None:
    if name not in args:
        return default
    i = args.index(name)
    if i + 1 >= len(args):
        return default
    return args[i + 1]


def main() -> int:
    args = sys.argv[1:]
    run_tag = _arg_value(args, "--run-tag")
    case_id = _arg_value(args, "--case-id") or run_tag
    llm_profile = _arg_value(args, "--llm-profile") or _arg_value(args, "--model-profile")
    entry = Path(__file__).parent / "scripts" / "run_baseline_stage.py"
    if not entry.exists():
        print(f"Missing baseline stage entrypoint: {entry}", file=sys.stderr)
        return 2

    env = os.environ.copy()
    apply_formal_runtime_env(env, force_model=not bool(llm_profile), baseline_search_enabled=False)
    if case_id:
        env.setdefault("LLM_LCA_CASE_ID", case_id)
    if run_tag:
        env.setdefault("LLM_LCA_RUN_LABEL", run_tag)
    return subprocess.run([sys.executable, str(entry), *args], env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

from pathlib import Path
from datetime import datetime
import argparse
import json
import os
import shlex
import subprocess
import sys
from typing import Any


def load_yaml(path: Path) -> Any:
    try:
        import yaml
    except Exception as e:
        raise RuntimeError(
            "PyYAML is required to read benchmark YAML configs. "
            "Install with: pip install pyyaml"
        ) from e

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_command(obj: Any) -> str | list[str]:
    """
    Find the executable pipeline command in a benchmark config.

    Preferred keys:
      - pipeline_command
      - command
      - run_command
      - shell_command
    """
    preferred = [
        "pipeline_command",
        "command",
        "run_command",
        "shell_command",
    ]

    if isinstance(obj, dict):
        for key in preferred:
            value = obj.get(key)
            if isinstance(value, (str, list)) and value:
                return value

        # Search nested dictionaries as fallback.
        for value in obj.values():
            try:
                return find_command(value)
            except KeyError:
                pass

    if isinstance(obj, list):
        for value in obj:
            try:
                return find_command(value)
            except KeyError:
                pass

    raise KeyError(
        "No pipeline command found in config. Expected one of: "
        "pipeline_command, command, run_command, shell_command"
    )


def normalize_command(command: str | list[str]) -> tuple[list[str] | str, bool]:
    """
    Return (command, shell).

    YAML may store the command as:
      - a long string
      - a list of argv tokens
    """
    if isinstance(command, list):
        return [str(x) for x in command], False

    if not isinstance(command, str):
        raise TypeError(f"Unsupported command type: {type(command).__name__}")

    command = command.strip()
    if not command:
        raise ValueError("Empty pipeline command")

    # Use shell=True for YAML multiline commands with backslashes/quotes/env syntax.
    return command, True


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run an LLM-LCA benchmark case from a YAML config."
    )
    ap.add_argument("--config", required=True, help="Path to benchmark YAML config.")
    ap.add_argument("--dry-run", action="store_true", help="Print command without executing.")
    args = ap.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    cfg = load_yaml(config_path)
    command = find_command(cfg)
    cmd, shell = normalize_command(command)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path("artifacts/experiment_runs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{config_path.stem}_{run_id}.log"

    env = os.environ.copy()
    env["PYTHONPATH"] = ".:" + env.get("PYTHONPATH", "")

    print("=== RUN EXPERIMENT FROM YAML ===")
    print("config:", config_path)
    print("shell:", shell)
    print("log:", log_path)
    print("command:")
    if isinstance(cmd, list):
        print(" ".join(shlex.quote(x) for x in cmd))
    else:
        print(cmd)

    if args.dry_run:
        return 0

    with log_path.open("w", encoding="utf-8") as log:
        log.write("=== RUN EXPERIMENT FROM YAML ===\n")
        log.write(f"config: {config_path}\n")
        log.write(f"shell: {shell}\n")
        log.write("command:\n")
        log.write((" ".join(shlex.quote(x) for x in cmd) if isinstance(cmd, list) else cmd) + "\n\n")
        log.flush()

        proc = subprocess.Popen(
            cmd,
            shell=shell,
            cwd=Path.cwd(),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)

        rc = proc.wait()
        log.write(f"\nRETURN_CODE={rc}\n")

    if rc != 0:
        print(f"\n[FAILED] returncode={rc}")
        print("log:", log_path)
        return rc

    print("\n[OK] experiment completed")
    print("log:", log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

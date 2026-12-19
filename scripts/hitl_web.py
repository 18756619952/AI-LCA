#!/usr/bin/env python3
from __future__ import annotations

"""Run the localhost-only HITL expert review interface."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hitl.web import make_server


def main() -> int:
    parser = argparse.ArgumentParser(description="Local browser interface for system-first HITL review")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--expert-id", required=True)
    parser.add_argument("--host", default="127.0.0.1", help="Keep the default localhost binding for confidential tasks")
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("the expert interface must bind to localhost; use a reverse proxy only after an independent security review")
    server = make_server(args.run_dir.resolve(), args.expert_id, args.host, args.port)
    print(f"HITL expert interface: http://{args.host}:{args.port}/?expert={args.expert_id}")
    print("Local-only server; press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping HITL expert interface")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

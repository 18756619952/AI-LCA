#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Print a compact summary of an LCI Semantic Graph v1 artifact.")
    ap.add_argument("--input", required=True)
    args = ap.parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    validity = data.get("validity") or {}
    print("LCI-SG:", args.input)
    print("  product:", (data.get("product") or {}).get("name"))
    print("  functional_unit:", ((data.get("functional_unit") or {}).get("resolved") or {}).get("node"))
    print("  records:", len(data.get("records") or []))
    print("  assumptions:", len(data.get("assumptions") or []))
    print("  review_items:", len(data.get("review_items") or []))
    print("  result_class:", validity.get("result_class"))
    print("  total_impact:", validity.get("total_impact"), validity.get("impact_unit"))
    print("  unresolved_required_count:", validity.get("unresolved_required_count"))

if __name__ == "__main__":
    main()

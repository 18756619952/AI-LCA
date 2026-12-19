#!/usr/bin/env python3
"""Run an explicit expert portfolio in a copied Brightway project."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hitl.io import read_json
from src.hitl.isolation import copy_brightway_project
from src.hitl.scoped_portfolios import recalculate_scoped_portfolio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--source-project', required=True)
    parser.add_argument('--database', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    required = {'case_model', 'items', 'interval', 'partitions', 'direct_strategy_ids',
                'mapping_by_sid', 'decisions', 'dispositions', 'expert_id'}
    if not isinstance(spec, dict) or required - spec.keys():
        parser.error('spec must contain all required fields documented in docs/HITL.md')
    if spec['interval'] not in {'conservative', 'central', 'ambitious'}:
        parser.error('invalid interval')
    output = args.output_dir.expanduser().resolve()
    isolation = output.parent / (output.name + '_isolation')
    if output.exists() or isolation.exists():
        parser.error('output and isolation directories must be new')
    isolation.mkdir(parents=True)
    project = copy_brightway_project(args.source_project, isolation)
    result = recalculate_scoped_portfolio(
        **{key: spec[key] for key in required}, product_mix=spec.get('product_mix'),
        project=project, database=args.database, output_dir=output,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

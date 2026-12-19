"""Write TEST_FIXTURE task inputs, never real inventories or expert records."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    documents = {
        'case_model.json': {
            'schema_version': 'TEST_FIXTURE', 'case_id': 'TEST_FIXTURE_CASE',
            'product_name': 'TEST_FIXTURE product', 'functional_unit': '1 kg product',
            'system_boundary': 'TEST_FIXTURE cradle-to-gate',
            'impact_unit': 'kg CO2-eq', 'impact_method': ['TEST_FIXTURE', 'GWP100'],
            'baseline_total_impact': 100.0,
            'records': [{'record_id': 'row_001', 'flow_name': 'TEST_FIXTURE material',
                         'amount': 1.0, 'unit': 'kg', 'impact': 80.0, 'impact_share': 0.8,
                         'exchange_type': 'technosphere'}],
            'hotspots': [{'record_id': 'row_001', 'impact': 80.0, 'impact_share': 0.8}],
        },
        'expert_roster.json': [{'expert_id': 'TEST_FIXTURE_EXPERT'}],
        'assignments.json': [{'expert_id': 'TEST_FIXTURE_EXPERT', 'case_id': 'TEST_FIXTURE_CASE'}],
    }
    for name, document in documents.items():
        (args.output_dir / name).write_text(json.dumps(document, indent=2), encoding='utf-8')
    print(f'Synthetic inputs only: {args.output_dir}')


if __name__ == '__main__':
    main()

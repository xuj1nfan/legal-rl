"""Compare trajectory CCR with the historical endpoint on the same rollout rows."""
import argparse
from pathlib import Path

from legal_rl.common import read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True,
                        help='Output of rollouts with --mechanism --ccr-endpoint-legacy')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.source)
    if not rows or not all('ccr_endpoint_legacy' in row for row in rows):
        parser.error('Supply results with the explicit ccr_endpoint_legacy contrast')
    write_jsonl(args.output, [
        {key: row.get(key) for key in ('id', 'task', 'checkpoint', 'ccr_protocol',
                                       'ECI', 'CCR_AUC', 'CCR_mean', 'ccr_endpoint_legacy')}
        for row in rows
    ])


if __name__ == '__main__':
    main()

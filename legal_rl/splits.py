"""Keep all trajectories of a question or case within one split."""
import argparse
import json
import math
from pathlib import Path
import random

SPLITS = ('train', 'probe', 'dev', 'test')


def question_id(row):
    key = row.get('case_id') or row.get('question_id') or row.get('id') or row.get('sample_id')
    if not isinstance(key, str) or not key.strip():
        raise ValueError('Provide a nonempty string question or case ID')
    return key


def question_keys(row):
    return {question_id(row), row.get('question_id') or row.get('id') or question_id(row)}


def validate_disjoint(splits):
    seen = {}
    for split, rows in splits.items():
        for row in rows:
            if row.get('split', split) != split:
                raise ValueError(f"{question_id(row)} has an inconsistent split field")
            for key in question_keys(row):
                previous = seen.setdefault(key, split)
                if previous != split:
                    raise ValueError(f'{key} occurs in both {previous} and {split}')


def with_case_ids(rows):
    """Propagate case IDs among records with the same question ID."""
    cases = {}
    for row in rows:
        key = row.get('question_id') or row.get('id')
        case = row.get('case_id')
        if key and case and cases.setdefault(key, case) != case:
            raise ValueError(f'Conflicting cases for {key}')
    result = []
    for row in rows:
        key = row.get('question_id') or row.get('id')
        result.append({**row, 'case_id': cases[key]} if key in cases and not row.get('case_id') else row)
    return result


def split_questions(rows, fractions, seed):
    if len(fractions) != len(SPLITS) or any(not math.isfinite(x) or x < 0 for x in fractions) or abs(sum(fractions) - 1) > 1e-8:
        raise ValueError('Provide four nonnegative fractions summing to 1')
    rows = with_case_ids(rows)
    groups = sorted({question_id(row) for row in rows})
    random.Random(seed).shuffle(groups)
    assigned = {}
    start = 0
    for index, split in enumerate(SPLITS):
        end = round(len(groups) * sum(fractions[:index + 1]))
        assigned.update(dict.fromkeys(groups[start:end], split))
        start = end
    result = {split: [] for split in SPLITS}
    for row in rows:
        split = assigned[question_id(row)]
        result[split].append({**row, 'split': split})
    validate_disjoint(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fractions', type=float, nargs=4, default=(.7, .1, .1, .1))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding='utf-8').splitlines() if line.strip()]
    splits = split_questions(rows, args.fractions, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, values in splits.items():
        (args.output / f'{name}.jsonl').write_text(
            ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in values), encoding='utf-8')


if __name__ == '__main__':
    main()

"""Prepare seed diagnostics for training; counterfactuals are never seed text."""
import argparse
from collections import defaultdict, Counter
import json
from .common import read_jsonl, write_jsonl
from .mechanism import quadrant, branch_prefix


def rates(path):
    groups = defaultdict(list)
    for row in read_jsonl(path): groups[row['id']].append(float(row['correct']))
    return {k: sum(v)/len(v) for k, v in groups.items()}


def prepare_rows(rows, before=None, after=None, ccr_threshold=None, drop_invalid=False):
    if ccr_threshold is None:
        raise ValueError('Supply the locked CCR-AUC threshold from base development data')
    before, after = before or {}, after or {}
    out = []
    for row in rows:
        if drop_invalid and row.get('diagnostic_status') != 'ok': continue
        r = dict(row)
        r['group'] = quadrant(r.get('ECI'), r.get('CCR_AUC'), ccr_threshold) if r.get('diagnostic_status') == 'ok' else None
        r.pop('branch_prefix', None)
        if r['id'] in before:
            r['U'] = 4*before[r['id']]*(1-before[r['id']])
            if r['id'] in after: r['gain'] = after[r['id']]-before[r['id']]
        if r.get('diagnostic_status') == 'ok' and r.get('bottleneck'):
            # Seed correctness is not a condition: jumps locate wrong decisions too.
            r['branch_prefix'] = branch_prefix(r['completion'], r['bottleneck'])
        out.append(r)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--output', required=True)
    p.add_argument('--drop-invalid', action='store_true', help='Use the same valid diagnostic pool across all five groups')
    p.add_argument('--before'); p.add_argument('--after')
    p.add_argument('--ccr-threshold', type=float, required=True)
    a = p.parse_args()
    rows = read_jsonl(a.data)
    out = prepare_rows(rows, rates(a.before) if a.before else None,
                       rates(a.after) if a.after else None, a.ccr_threshold, a.drop_invalid)
    def losses(path):
        values = defaultdict(list)
        for row in read_jsonl(path):
            if row.get('gold_nll') is not None: values[row['id']].append(row['gold_nll'])
        return {k: sum(v)/len(v) for k, v in values.items()}
    if a.before and a.after:
        before, after = losses(a.before), losses(a.after)
        for row in out:
            if row['id'] in before and row['id'] in after: row['loss_gain'] = before[row['id']]-after[row['id']]
    write_jsonl(a.output, out)
    unique = {r['id']: r for r in rows}
    valid = [r for r in unique.values() if r.get('diagnostic_status') == 'ok']
    print(json.dumps(dict(total_questions=len(unique), valid_diagnostics=len(valid),
                          output_rows=len(out), quadrants=dict(Counter(quadrant(r.get('ECI'), r.get('CCR_AUC'), a.ccr_threshold) or 'unknown' for r in valid))), ensure_ascii=False))


if __name__ == '__main__': main()

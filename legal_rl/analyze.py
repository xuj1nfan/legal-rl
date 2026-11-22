"""Behavior transitions, question-level flip aggregation and stratified correlations."""
import argparse
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
from .common import read_jsonl, write_jsonl, SLOTS
from .mechanism import GROUPS, sampling_weight, quadrant


def aggregate_flips(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['task'], row['id'], row.get('intervention_slot'))].append(row)
    out = []
    for (task, question, slot), samples in groups.items():
        valid = [r for r in samples if r.get('intervention_status') == 'ok']
        record = {k: v for k, v in samples[0].items() if k not in ('C', 'E', 'Q', 'd')}
        record.update(task=task, id=question, intervention_slot=slot, total_trajectories=len(samples), valid_trajectories=len(valid))
        for feature in ('C', 'E', 'Q'):
            record[feature] = float(np.mean([r[feature] for r in valid])) if valid else None
        out.append(record)
    return out


def correlations(rows, seed=42, bootstrap=1000):
    rng = np.random.default_rng(seed); out = []
    for task in sorted({r['task'] for r in rows}):
        task_rows = [r for r in rows if r['task'] == task]
        for slot in sorted({r.get('intervention_slot') or 'unspecified' for r in task_rows}):
            slot_rows = [r for r in task_rows if (r.get('intervention_slot') or 'unspecified') == slot]
            for group in ('all',) + GROUPS:
                subset = slot_rows if group == 'all' else [r for r in slot_rows if r.get('group') == group]
                for feature in ('C', 'E', 'Q'):
                    for target in ('gain', 'loss_gain'):
                        pairs = np.array([(r[feature], r[target]) for r in subset if r.get(feature) is not None and r.get(target) is not None])
                        rho = pv = None; ci = None
                        if len(pairs) >= 3 and all(np.ptp(pairs[:, j]) > 0 for j in (0, 1)):
                            rho, pv = map(float, spearmanr(pairs[:, 0], pairs[:, 1]))
                            draws = []
                            for _ in range(bootstrap):
                                sample = pairs[rng.integers(len(pairs), size=len(pairs))]
                                if all(np.ptp(sample[:, j]) > 0 for j in (0, 1)):
                                    draws.append(float(spearmanr(sample[:, 0], sample[:, 1]).statistic))
                            if draws: ci = np.quantile(draws, [.025, .975]).tolist()
                        out.append(dict(task=task, slot=slot, group=group, feature=feature, target=target, n=len(pairs), rho=rho, p=pv, ci95=ci))
    # Benjamini-Hochberg across all reported non-null comparisons.
    tested = sorted([r for r in out if r['p'] is not None], key=lambda r: r['p'])
    adjusted = 1.
    for i in range(len(tested)-1, -1, -1):
        adjusted = min(adjusted, tested[i]['p']*len(tested)/(i+1)); tested[i]['q_bh'] = adjusted
    return out


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('transitions'); s.add_argument('--base', required=True); s.add_argument('--grpo', required=True); s.add_argument('--output', required=True)
    for command in ('aggregate-flips', 'correlate', 'select'):
        s = sub.add_parser(command); s.add_argument('--data', required=True); s.add_argument('--output', required=True)
        if command == 'correlate':
            s.add_argument('--seed', type=int, default=42); s.add_argument('--bootstrap', type=int, default=1000)
        if command == 'select':
            s.add_argument('--count', type=int, required=True)
            s.add_argument('--method', choices=['random', 'conventional', 'mechanism'], default='mechanism')
            s.add_argument('--eci-threshold', type=float, default=.8); s.add_argument('--ccr-threshold', type=float, default=.01)
            s.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.command == 'transitions':
        base = {(r['id'], r.get('sample', 0)): r for r in read_jsonl(a.base)}
        groups = defaultdict(list)
        for r in read_jsonl(a.grpo):
            b = base.get((r['id'], r.get('sample', 0)))
            if b and not b['correct'] and r['correct']: groups[r['task']].append((b, r))
        out = []
        for task, pairs in groups.items():
            for slot in SLOTS:
                valid = [(b, r) for b, r in pairs if b['slots'].get(slot) and r['slots'].get(slot)]
                out.append(dict(task=task, slot=slot, improved_pairs=len(pairs), valid_pairs=len(valid),
                                flip_rate=float(np.mean([b['slots'][slot] != r['slots'][slot] for b, r in valid])) if valid else None))
    elif a.command == 'aggregate-flips': out = aggregate_flips(read_jsonl(a.data))
    elif a.command == 'correlate':
        rows = read_jsonl(a.data)
        keys = [(r['task'], r['id'], r.get('intervention_slot')) for r in rows]
        if len(keys) != len(set(keys)): p.error('Aggregate trajectories with aggregate-flips before correlations')
        out = correlations(rows, a.seed, a.bootstrap)
    else:
        unique = {}
        for row in read_jsonl(a.data): unique.setdefault(row['id'], row)
        rows = list(unique.values()); rng = np.random.default_rng(a.seed)
        if a.count < 0: p.error('count must be nonnegative')
        if a.method == 'random': rng.shuffle(rows)
        else:
            for r in rows: r['group'] = quadrant(r.get('ECI'), r.get('CCR'), a.eci_threshold, a.ccr_threshold)
            try: weights = np.array([sampling_weight(r, 'gating' if a.method == 'mechanism' else 'learnalign') for r in rows])
            except ValueError as error: p.error(str(error))
            eligible = np.flatnonzero(weights > 0)
            indices = rng.choice(eligible, size=min(a.count, len(eligible)), replace=False, p=weights[eligible]/weights[eligible].sum()) if len(eligible) else []
            rows = [rows[i] for i in indices]
        out = rows[:a.count]
    write_jsonl(a.output, out)


if __name__ == '__main__': main()

"""Behavior transitions, question-level flip aggregation and stratified correlations."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from .common import read_jsonl, write_jsonl, SLOTS
from .mechanism import GROUPS, sampling_weight, quadrant
from .splits import validate_disjoint


def mechanism_summary(rows):
    eci = [r for r in rows if r['eci_status'] == 'ok']
    ccr = [r for r in rows if r['ccr_status'] == 'ok']
    paired = [r for r in ccr if r.get('ccr_endpoint_legacy') is not None]
    summary = dict(n=len(rows), eci_valid=len(eci), ccr_valid=len(ccr), endpoint_pairs=len(paired),
                   eci_coverage=len(eci)/len(rows), ccr_coverage=len(ccr)/len(rows),
                   eci_failures=dict(Counter(r['eci_status'] for r in rows if r['eci_status'] != 'ok')),
                   ccr_failures=dict(Counter(r['ccr_status'] for r in rows if r['ccr_status'] != 'ok')),
                   accuracy=mean(r['correct'] for r in rows),
                   macro_f1=f1_score([r['answer'] for r in rows], [r['prediction'] or '' for r in rows],
                                     labels=sorted({label for r in rows for label in r['labels']}),
                                     average='macro', zero_division=0))
    formats = [r['structure_valid'] for r in rows if 'structure_valid' in r]
    summary['structure_valid_rate'] = mean(formats) if formats else None
    summary['ECI_rate'] = mean(r['ECI'] for r in eci) if eci else None
    summary['top1_tie_rate'] = mean(r['top1_tied'] for r in eci) if eci else None
    summary['final_tied_first_rate'] = mean(r['final_tied_first'] for r in eci) if eci else None
    for valid, fields in ((eci, ('EarlyRank', 'P0_final', 'Top1Margin')),
                          (ccr, ('CCR_AUC', 'CCR_mean', 'reasoning_tokens', 'slot_count', 'measurement_points')),
                          (paired, ('ccr_endpoint_legacy',))):
        summary.update({key: mean(r[key] for r in valid) if valid else None for key in fields})
    costs = [row['ccr_cost'] for row in ccr if 'ccr_cost' in row]
    peaks = [cost['peak_cuda_bytes'] for cost in costs if cost['peak_cuda_bytes'] is not None]
    summary['ccr_cost'] = dict(seconds=sum(cost['seconds'] for cost in costs),
                               peak_cuda_bytes=max(peaks) if peaks else None) if costs else None
    return summary


def protocol(row):
    fields = ('model', 'labels', 'candidate_protocol', 'candidate_token_ids', 'scoring_anchor_ids',
              'intervention', 'ccr_protocol', 'length_norm', 'measure_points', 'CCR_temperature', 'rollout_temperature', 'rollout_max_new_tokens', 'rollout_seed')
    return tuple(row[key] for key in fields)


def checkpoint_comparison(dev, base, current, milestone, budget, behavior):
    def index(rows):
        by_id = {(r['task'], r['id']): r for r in rows}
        if len(by_id) != len(rows):
            raise ValueError('Expected one evaluation row per task and question ID')
        return by_id

    dev, base, current = map(index, (dev, base, current))
    if not base or base.keys() != current.keys():
        raise ValueError('Base and checkpoint evaluation require identical nonempty task/question IDs')
    validate_disjoint({'dev': dev.values(), 'test': base.values()})
    validate_disjoint({'dev': dev.values(), 'test': current.values()})
    if any(r['checkpoint_adapter'] is not None or r.get('checkpoint_kind') == 'full'
           for r in [*dev.values(), *base.values()]):
        raise ValueError('Development and comparison baseline must use the unmodified base')
    out = []
    for task in sorted({task for task, _ in base}):
        pairs = [(r, current[key]) for key, r in base.items() if key[0] == task]
        calibration = [r for (name, _), r in dev.items() if name == task]
        aucs = [r['CCR_AUC'] for r in calibration if r['ccr_status'] == 'ok']
        if not aucs:
            raise ValueError(f'{task}: no valid base development CCR-AUC to calibrate')
        threshold = median(aucs)
        baseline, evaluated = map(list, zip(*pairs))
        checkpoint = evaluated[0]['checkpoint']
        locked = protocol(baseline[0])
        if any(protocol(r) != locked for r in calibration + baseline + evaluated):
            raise ValueError(f'{task}: candidate, generation, model or intervention protocol differs')
        if any(r['checkpoint'] != checkpoint for r in evaluated):
            raise ValueError(f'{task}: supply one checkpoint per comparison')

        def group(row):
            if row['eci_status'] != 'ok' or row['ccr_status'] != 'ok':
                return None
            return quadrant(row['ECI'], row['CCR_AUC'], threshold)

        before, after = Counter(), Counter()
        moves = Counter()
        for a, b in pairs:
            if a['answer'] != b['answer'] or a['text'] != b['text']:
                raise ValueError(f"{task}/{a['id']}: question or gold answer changed")
            g0, g1 = group(a), group(b)
            if g0 is not None:
                before[g0] += 1
            if g1 is not None:
                after[g1] += 1
            if g0 is not None and g1 is not None:
                moves[g0, g1] += 1
            fields = ('prediction', 'ECI', 'EarlyRank', 'P0_final', 'Top1Margin', 'CCR_AUC', 'CCR_mean',
                      'reasoning_tokens', 'slot_count', 'eci_status', 'ccr_status')
            out.append(dict(record_type='question', task=task, id=a['id'], answer=a['answer'],
                            checkpoint=checkpoint, milestone=milestone,
                            base={**{k: a.get(k) for k in fields}, 'quadrant': g0},
                            evaluated={**{k: b.get(k) for k in fields}, 'quadrant': g1}))
        out.append(dict(record_type='summary', task=task, checkpoint=checkpoint, milestone=milestone,
                        base_checkpoint=baseline[0]['checkpoint'],
                        candidate_protocol=baseline[0]['candidate_protocol'], intervention=baseline[0]['intervention'],
                        CCR_AUC_threshold=threshold, dev_n=len(calibration), dev_valid=len(aucs),
                        base=mechanism_summary(baseline), evaluated=mechanism_summary(evaluated),
                        base_quadrants={g: before[g] for g in GROUPS}, quadrants={g: after[g] for g in GROUPS},
                        migration_n=sum(moves.values()), migrations={g: {h: moves[g, h] for h in GROUPS} for g in GROUPS},
                        training_budget=budget, behavior=[r for r in behavior if r['record_type'] == 'summary'
                            and r['task'] == task and r['checkpoint'] in (baseline[0]['checkpoint'], checkpoint)]))
    return out


def behavior_results(flips, pairs):
    out = []
    groups = defaultdict(list)
    for row in flips:
        kind = row['flip_annotation']['kind']
        groups[row['task'], row['checkpoint'], 'control' if kind == 'control' else 'flip'].append(row)
    for (task, checkpoint, kind), rows in groups.items():
        valid = [r for r in rows if r['intervention_status'] == 'ok']
        summary = dict(record_type='summary', task=task, checkpoint=checkpoint, kind=kind,
                       n=len(rows), valid=len(valid))
        for key in ('C', 'E', 'Q'):
            samples = [r[key] for r in valid if r[key] is not None]
            summary[key] = mean(samples) if samples else None
            summary[key + '_n'] = len(samples)
        out.append(summary)

    by_pair = defaultdict(list)
    for row in pairs:
        by_pair[row['task'], row['checkpoint'], row['pair_id']].append(row)
    totals = defaultdict(list)
    for (task, checkpoint, pair_id), rows in by_pair.items():
        sides = {r['pair_side']: r for r in rows}
        if len(rows) != 2 or sides.keys() != {'original', 'variant'}:
            raise ValueError(f'{pair_id}: expected one original and one variant')
        a, b = sides['original'], sides['variant']
        kind = a['pair_kind']
        if (kind not in ('decisive', 'irrelevant') or b['pair_kind'] != kind or a['labels'] != b['labels']
                or not all(r['verification_source'] for r in rows) or (a['answer'] != b['answer']) != (kind == 'decisive')):
            raise ValueError(f'{pair_id}: verified kind, source, candidate labels or gold relation is invalid')
        valid = all(r['prediction'] in r['labels'] for r in rows)
        both_correct = a['prediction'] == a['answer'] and b['prediction'] == b['answer']
        changed = a['prediction'] != b['prediction']
        record = dict(record_type='pair', task=task, checkpoint=checkpoint, kind=kind, pair_id=pair_id,
                      ids=[a['id'], b['id']], answers=[a['answer'], b['answer']],
                      verification_sources=[a['verification_source'], b['verification_source']],
                      predictions=[a['prediction'], b['prediction']], valid=valid,
                      both_correct=both_correct, variant_correct=b['prediction'] == b['answer'],
                      label_changed=changed if valid else None,
                      expected_response=(both_correct if kind == 'decisive' else not changed) if valid else None)
        totals[task, checkpoint, kind].append(record)
        out.append(record)
    for (task, checkpoint, kind), rows in totals.items():
        valid = [r for r in rows if r['valid']]
        out.append(dict(record_type='summary', task=task, checkpoint=checkpoint, kind=kind,
                        n=len(rows), valid=len(valid), pair_accuracy=mean(r['both_correct'] for r in rows),
                        variant_accuracy=mean(r['variant_correct'] for r in rows),
                        label_change_rate=mean(r['label_changed'] for r in valid) if valid else None,
                        expected_response_rate=mean(r['expected_response'] for r in valid) if valid else None))
    return out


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
    s = sub.add_parser('mechanism-summary')
    s.add_argument('--data', required=True); s.add_argument('--output', required=True)
    s = sub.add_parser('checkpoint')
    s.add_argument('--base-dev', required=True); s.add_argument('--base', required=True); s.add_argument('--data', required=True)
    s.add_argument('--milestone', type=int, choices=(0, 25, 50, 100), required=True)
    s.add_argument('--training-budget'); s.add_argument('--behavior'); s.add_argument('--output', required=True)
    s = sub.add_parser('behavior')
    s.add_argument('--flips'); s.add_argument('--pairs'); s.add_argument('--output', required=True)
    s = sub.add_parser('transitions'); s.add_argument('--base', required=True); s.add_argument('--grpo', required=True); s.add_argument('--output', required=True)
    for command in ('aggregate-flips', 'correlate', 'select'):
        s = sub.add_parser(command); s.add_argument('--data', required=True); s.add_argument('--output', required=True)
        if command == 'correlate':
            s.add_argument('--seed', type=int, default=42); s.add_argument('--bootstrap', type=int, default=1000)
        if command == 'select':
            s.add_argument('--count', type=int, required=True)
            s.add_argument('--method', choices=['random', 'conventional', 'mechanism'], default='mechanism')
            s.add_argument('--ccr-threshold', type=float)
            s.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.command == 'mechanism-summary':
        groups = defaultdict(list)
        for row in read_jsonl(a.data):
            key = (row['task'], row['checkpoint'], row.get('split'), row['candidate_protocol'], row['intervention'],
                   row.get('ccr_protocol'), row.get('length_norm'), row.get('CCR_temperature'), row.get('measure_points'))
            groups[key].append(row)
        out = [dict(task=task, checkpoint=checkpoint, split=split, candidate_protocol=candidate_protocol,
                    intervention=intervention, ccr_protocol=ccr_protocol, length_norm=length_norm,
                    CCR_temperature=tau, measure_points=points, **mechanism_summary(rows))
               for (task, checkpoint, split, candidate_protocol, intervention, ccr_protocol, length_norm, tau, points), rows in groups.items()]
    elif a.command == 'checkpoint':
        budget = json.loads(Path(a.training_budget).read_text()) if a.training_budget else None
        behavior = read_jsonl(a.behavior) if a.behavior else []
        out = checkpoint_comparison(read_jsonl(a.base_dev), read_jsonl(a.base), read_jsonl(a.data),
                                    a.milestone, budget, behavior)
    elif a.command == 'behavior':
        if not (a.flips or a.pairs):
            p.error('Specify --flips or --pairs')
        out = behavior_results(read_jsonl(a.flips) if a.flips else [], read_jsonl(a.pairs) if a.pairs else [])
    elif a.command == 'transitions':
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
            if a.method == 'mechanism' and a.ccr_threshold is None:
                p.error('--ccr-threshold must be calibrated on base development data')
            if a.method == 'mechanism':
                for r in rows:
                    r['group'] = quadrant(r.get('ECI'), r.get('CCR_AUC'), a.ccr_threshold)
            try: weights = np.array([sampling_weight(r, 'gating' if a.method == 'mechanism' else 'learnalign') for r in rows])
            except ValueError as error: p.error(str(error))
            eligible = np.flatnonzero(weights > 0)
            indices = rng.choice(eligible, size=min(a.count, len(eligible)), replace=False, p=weights[eligible]/weights[eligible].sum()) if len(eligible) else []
            rows = [rows[i] for i in indices]
        out = rows[:a.count]
    write_jsonl(a.output, out)


if __name__ == '__main__': main()

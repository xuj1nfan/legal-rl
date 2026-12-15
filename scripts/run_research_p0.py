"""Run the CPU audits and analyses in real_plan.md against the frozen Section 3 data."""

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from legal_rl.structure import MARKERS, slot_pattern
from scripts.diagnose_section3_dpo import RECOVERY
from scripts.section3_offline_data import (
    ARCHIVE, ROOT, RUN, STAGES, csv_rows, jsonl, key_fields, measurements, original_rollout, required, write_csv,
)

FINAL_MARKER = re.compile(slot_pattern('final'), re.I)
GROUPS = ('eci1_high', 'eci1_low', 'eci0_high', 'eci0_low', 'missing')
STATES = ('correct', 'legal_wrong', 'invalid')
SEED = 42
THRESHOLDS = ROOT / 'qwen35_sft_experiment_summary/tables/base_ccr_thresholds.csv'


@dataclass(frozen=True)
class Readout:
    first: str
    top: tuple
    margin: float
    entropy: float


@dataclass(frozen=True)
class Question:
    case: str
    gold: str
    strict: str | None
    restored: str | None
    parse_status: str
    original: Readout
    anchor: Readout | None
    end: Readout | None
    curve_status: str
    length: int | None
    endpoint_kl: float | None
    ccr_mean: float | None
    ccr_auc: float | None


def readout(labels, probabilities, scores=None):
    values = np.asarray(scores if scores is not None else probabilities, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    required(len(values) == len(p) == len(labels) and len(labels) >= 2 and
             np.isfinite(values).all() and (p >= 0).all() and np.isclose(p.sum(), 1),
             'Invalid candidate distribution')
    positive = p[p > 0]
    top = tuple(label for label, score in zip(labels, values) if score == values.max())
    sorted_p = np.sort(p)
    return Readout(top[0], top, float(sorted_p[-1] - sorted_p[-2]), float(-positive @ np.log(positive)))


def answer_state(answer, gold):
    if answer is None:
        return 'invalid'
    return 'correct' if answer == gold else 'legal_wrong'


def parse_answer(raw, dataset):
    marker = FINAL_MARKER.search(raw['completion'])
    tail = raw['completion'][marker.end():].strip() if marker else ''
    line = tail.splitlines()[0].strip() if tail else ''
    labels = raw['labels']
    strict = line if line in labels else None
    if strict:
        return strict, strict, 'legal_label'
    if not marker:
        return None, None, 'missing_final_marker'
    if not line:
        return None, None, 'empty_conclusion'
    match = RECOVERY.match(line) if dataset == 'lexeval' else None
    if match and match[1] in labels:
        return None, match[1], 'recovered_leading_option'
    return None, None, 'illegal_conclusion_line'


def eci(start, final):
    return None if start is None or final is None else int(final in start.top)


def zone(value, auc, threshold):
    if value is None or auc is None:
        return 'missing'
    return f'eci{value}_{"high" if auc > threshold else "low"}'


def load_questions(archive, cache):
    frozen = measurements(cache)
    groups, protocols = {}, []
    baseline_identity, baselines, dataset_ids = {}, {}, {}
    for key in STAGES:
        dataset, size, method, milestone = key
        task = key[:2]
        questions = {}
        path = original_rollout(archive, key)
        checkpoints = set()
        for raw in jsonl(path):
            qid = raw['question_id']
            ref = (key, qid)
            required(qid in frozen[key] and qid not in questions, f'{ref}: unexpected or duplicate ID')
            saved = frozen[key][qid]
            labels, gold = tuple(raw['labels']), raw['answer']
            identity = (raw['case_id'], gold, labels)
            required(len(set(labels)) == len(labels) and gold in labels and bool(raw['case_id']),
                     f'{ref}: invalid case or candidates')
            required(baseline_identity.setdefault((dataset, qid), identity) == identity and
                     all(raw[name] == saved[name] for name in ('case_id', 'answer', 'prediction')),
                     f'{ref}: case, gold, prediction or candidate order changed')
            checkpoint = raw['checkpoint']
            checkpoints.add(checkpoint)
            required(Path(raw['model']).name.lower().endswith(f'-{size}') and
                     raw['scoring_anchor'] == f'[{MARKERS["final"]}]' and
                     raw['CCR_temperature'] == 1.5 and not raw['length_norm'] and
                     raw['candidate_protocol'] == 'fixed-verbalizer-v2' and
                     raw['candidate_verbalizers'] == [f' {label}' for label in labels],
                     f'{ref}: unexpected model or scoring protocol')
            if method == 'base':
                required(raw['checkpoint_adapter'] is None and checkpoint == raw['model'],
                         f'{ref}: base contains an adapter')
            else:
                parts = Path(checkpoint).parts
                required(parts[-3:] == (method, size, f'checkpoint-{milestone:03d}'),
                         f'{ref}: checkpoint path does not match stage')
            strict, restored, parse_status = parse_answer(raw, dataset)
            required(strict == saved['prediction'] and (strict == gold) == saved['final_correct'],
                     f'{ref}: strict parse does not reproduce the cache')
            scores = raw.get('P0_scores') or saved['p0_scores_supplement']
            values = np.asarray(scores, dtype=float) / raw['CCR_temperature']
            required(values.shape == (len(labels),), f'{ref}: original scores missing')
            shifted = np.exp(values - values.max())
            original = readout(labels, shifted / shifted.sum(), scores)
            required(original.first == saved['early_label'] and (original.first == gold) == saved['early_correct'] and
                     eci(original, strict) == saved['ECI'], f'{ref}: original readout does not reproduce the cache')
            curve = raw.get('CCR_curve')
            length, auc, strength = (saved[k] for k in ('reasoning_tokens', 'CCR_AUC', 'CCR_mean'))
            anchor, end, endpoint_kl = None, None, None
            if curve:
                positions = [point['t'] for point in curve]
                required(length and positions[0] == 0 and positions[-1] == length and
                         all(a < b for a, b in zip(positions, positions[1:])) and auc is not None and
                         np.isclose(strength, auc / length) and curve[0]['p_full'] == curve[0]['p_blocked'],
                         f'{ref}: invalid curve boundaries or CCR')
                anchor = readout(labels, curve[0]['p_full'])
                end = readout(labels, curve[-1]['p_full'])
                endpoint_kl = curve[-1]['d']
                required(np.isfinite(endpoint_kl) and endpoint_kl >= 0, f'{ref}: invalid endpoint KL')
            else:
                required(auc is None and strength is None, f'{ref}: cached CCR lacks its original curve')
            questions[qid] = Question(raw['case_id'], gold, strict, restored, parse_status, original,
                                      anchor, end, saved['ccr_status'], length, endpoint_kl, strength, auc)
        required(questions.keys() == frozen[key].keys() and len(checkpoints) == 1, f'{key}: incomplete archive')
        if method == 'base':
            baselines[task] = questions.keys()
            required(questions.keys() == dataset_ids.setdefault(dataset, questions.keys()),
                     f'{task}: the two sizes cover different base questions')
        required(questions.keys() == baselines[task], f'{key}: checkpoint and base cover different questions')
        groups[key] = questions
        protocols.append(dict(**key_fields(key), source=str(path), checkpoint=next(iter(checkpoints)), rows=len(questions)))
    return groups, protocols


def read_thresholds(path):
    thresholds = {}
    for row in csv_rows(path):
        task = (row['dataset'].lower(), row['model'].lower().split('-')[-1])
        threshold = float(row['ccr_auc_threshold'])
        required(task not in thresholds and np.isfinite(threshold) and threshold >= 0,
                 f'{task}: invalid frozen threshold')
        thresholds[task] = threshold
    required(set(thresholds) == {key[:2] for key in STAGES}, 'Frozen thresholds must cover all task and size combinations')
    return thresholds


def as_fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def boot_ratio(numerator, denominator, scale=1):
    output = np.full(len(numerator), np.nan)
    return np.divide(scale * numerator, denominator, out=output, where=denominator > 0)


def interval(name, draws):
    values = draws[np.isfinite(draws)]
    bounds = np.quantile(values, [.025, .975]).tolist() if len(values) else (None, None)
    return {f'{name}_lo': bounds[0], f'{name}_hi': bounds[1], f'{name}_bootstrap_n': len(values)}


class CaseBootstrap:
    def __init__(self, cases, repetitions, seed):
        unique, self.index = np.unique(cases, return_inverse=True)
        self.count = len(unique)
        self.weights = np.random.default_rng(seed).multinomial(
            self.count, np.full(self.count, 1 / self.count), size=repetitions).astype(float)

    def totals(self, *columns, indices=None):
        groups = self.index if indices is None else self.index[indices]
        by_case = np.zeros((self.count, len(columns)))
        np.add.at(by_case, groups, np.column_stack(columns))
        return (self.weights @ by_case).T


def audit_stage(key, rows, threshold, boot):
    detail = []
    for qid, q in rows.items():
        old, anchored, end = q.original, q.anchor, q.end
        detail.append(dict(
            **key_fields(key), question_id=qid, case_id=q.case, gold=q.gold, parse_status=q.parse_status,
            strict=q.strict, restored=q.restored, strict_status=answer_state(q.strict, q.gold),
            restored_status=answer_state(q.restored, q.gold), curve_status=q.curve_status,
            curve_valid=anchored is not None, start_original=old.first, start_original_tie=len(old.top) > 1,
            start_anchored=anchored.first if anchored else None, start_anchored_tie=len(anchored.top) > 1 if anchored else None,
            end_anchored=end.first if end else None, end_anchored_tie=len(end.top) > 1 if end else None,
            original_strict_eci=eci(old, q.strict), anchored_strict_eci=eci(anchored, q.strict),
            anchored_end_eci=eci(anchored, end.first) if end else None,
            original_strict_group=zone(eci(old, q.strict), q.ccr_auc, threshold),
            anchored_strict_group=zone(eci(anchored, q.strict), q.ccr_auc, threshold),
            anchored_end_group=zone(eci(anchored, end.first) if end else None, q.ccr_auc, threshold),
            endpoint_kl=q.endpoint_kl, ccr_mean=q.ccr_mean, ccr_auc=q.ccr_auc, reasoning_tokens=q.length,
        ))
    paired = [r for r in detail if r['curve_valid']]
    counts = Counter(r['parse_status'] for r in detail)
    missing = Counter(r['curve_status'] for r in detail if not r['curve_valid'])
    out = dict(**key_fields(key), n=len(detail), paired_n=len(paired), curve_missing_n=len(detail) - len(paired),
               missing_curve_reasons=json.dumps(missing, ensure_ascii=False, sort_keys=True),
               parse_status_counts=json.dumps(counts, ensure_ascii=False, sort_keys=True),
               strict_correct_n=sum(r['strict'] == r['gold'] for r in detail),
               strict_invalid_n=sum(r['strict'] is None for r in detail),
               restored_correct_n=sum(r['restored'] == r['gold'] for r in detail),
               restored_invalid_n=sum(r['restored'] is None for r in detail),
               start_original_correct_all_n=sum(r['start_original'] == r['gold'] for r in detail),
               start_agree_n=sum(r['start_original'] == r['start_anchored'] for r in paired),
               start_agree_rate=as_fraction(sum(r['start_original'] == r['start_anchored'] for r in paired), len(paired)),
               end_agree_n=sum(r['strict'] == r['end_anchored'] for r in paired),
               group_changed_n=sum(r['original_strict_group'] != r['anchored_strict_group'] for r in paired))
    for label in ('start_original', 'start_anchored', 'end_anchored', 'strict', 'restored'):
        out[f'{label}_correct_paired_n'] = sum(r[label] == r['gold'] for r in paired)
    for label in ('start_original', 'start_anchored', 'end_anchored'):
        out[f'{label}_ties_paired_n'] = sum(r[f'{label}_tie'] for r in paired)
    for label in ('original_strict_eci', 'anchored_strict_eci', 'anchored_end_eci'):
        valid = [r[label] for r in paired if r[label] is not None]
        out[f'{label}_paired_n'] = len(valid)
        out[f'{label}_paired_yes_n'] = sum(valid)
        out[f'{label}_paired_rate'] = as_fraction(sum(valid), len(valid))
        out[f'{label}_joint_correct_paired_n'] = sum(
            r[label] == 1 and r['end_anchored' if label == 'anchored_end_eci' else 'strict'] == r['gold']
            for r in paired)
    mask = boolean(r['curve_valid'] for r in detail)
    agree = boolean(r['start_original'] == r['start_anchored'] for r in detail) & mask
    original = boolean(r['start_original'] == r['gold'] for r in detail) & mask
    anchored = boolean(r['start_anchored'] == r['gold'] for r in detail) & mask
    final = boolean(r['strict'] == r['gold'] for r in detail) & mask
    readout_final = boolean(r['end_anchored'] == r['gold'] for r in detail) & mask
    differences = (anchored.astype(int) - original, readout_final.astype(int) - final)
    sampled_n, sampled_agree, *sampled_gaps = boot.totals(mask, agree, *differences)
    out.update(interval('start_agree_rate', boot_ratio(sampled_agree, sampled_n)))
    for label, difference, draws in zip(('anchor_minus_original_pp', 'readout_minus_strict_pp'),
                                        differences, sampled_gaps):
        out[label] = as_fraction(100 * int(difference.sum()), len(paired))
        out.update(interval(label, boot_ratio(draws, sampled_n, 100)))
    return out, detail


def parse_transitions(key, base, trained, boot):
    rows = []
    for protocol in ('strict', 'restored'):
        before, after = (np.array([answer_state(getattr(q, protocol), q.gold) for q in questions])
                         for questions in (base, trained))
        for origin in STATES:
            source = before == origin
            n = int(source.sum())
            destinations = [source & (after == target) for target in STATES]
            sampled_n, *samples = boot.totals(source, *destinations)
            for target, selected, sampled in zip(STATES, destinations, samples):
                count = int(selected.sum())
                rows.append(dict(**key_fields(key), protocol=protocol, base_status=origin, trained_status=target,
                                 base_status_n=n, n=count, rate_within_base_status=as_fraction(count, n),
                                 **interval('rate_within_base_status', boot_ratio(sampled, sampled_n))))
    return rows


def boolean(values):
    return np.fromiter(values, dtype=bool)


def compare(key, protocol, base, trained, eligible, start_field, end_field, threshold, boot):
    def extract(questions):
        early, final, flags, zones = [], [], [], []
        for q, included in zip(questions, eligible):
            start = getattr(q, start_field)
            end = getattr(q, end_field)
            end = end.first if end_field == 'end' and end else end
            value = eci(start, end) if included else None
            early.append(included and start.first == q.gold)
            final.append(included and end == q.gold)
            flags.append(value)
            zones.append(zone(value, q.ccr_auc, threshold))
        return np.array(early), np.array(final), np.array(flags), np.array(zones)

    early_b, final_b, eci_b, zones = extract(base)
    early_t, final_t, eci_t, _ = extract(trained)
    n = int(eligible.sum())
    kept, gained, lost = final_b & final_t, ~final_b & final_t, final_b & ~final_t
    wrong = eligible & ~final_b & ~final_t
    early_gain = ~early_b & early_t
    both = early_gain & gained
    eligible_gained = gained & ~early_b
    k01, k10 = kept & (eci_b == 0) & (eci_t == 1), kept & (eci_b == 1) & (eci_t == 0)
    g1, h1 = gained & (eci_t == 1), lost & (eci_b == 1)
    joint_b, joint_t = final_b & (eci_b == 1), final_t & (eci_t == 1)
    unclassified = boolean((b and x is None) or (t and y is None)
                           for b, t, x, y in zip(final_b, final_t, eci_b, eci_t))
    net = final_t.astype(int) - final_b
    delta_early = early_t.astype(int) - early_b
    delta_late = net - delta_early
    delta_joint = joint_t.astype(int) - joint_b
    explained = k01.astype(int) - k10 + g1 - h1
    residual = delta_joint - explained
    required(int(net.sum()) == gained.sum() - lost.sum() and
             np.array_equal(delta_joint, explained + residual) and not residual[~unclassified].any() and
             int(kept.sum() + gained.sum() + lost.sum() + wrong.sum()) == n,
             f'{key} {protocol}: decomposition failed')
    in_groups = [eligible & (zones == name) for name in GROUPS]
    required(sum(int(net[group].sum()) for group in in_groups) == net.sum() and
             sum(group.sum() for group in in_groups) == n, f'{key} {protocol}: group totals failed')
    results = dict(**key_fields(key), protocol=protocol, n=n,
                   n_cases=len(np.unique(boot.index[eligible])),
                   kept_n=int(kept.sum()), gained_n=int(gained.sum()), lost_n=int(lost.sum()), wrong_n=int(wrong.sum()),
                   early_gain_n=int(early_gain.sum()), overlap_n=int(both.sum()),
                   gained_base_early_wrong_n=int(eligible_gained.sum()),
                   base_early_correct_n=int(early_b.sum()), trained_early_correct_n=int(early_t.sum()),
                   base_final_correct_n=int(final_b.sum()), trained_final_correct_n=int(final_t.sum()),
                   base_joint_n=int(joint_b.sum()), trained_joint_n=int(joint_t.sum()),
                   k01_n=int(k01.sum()), k10_n=int(k10.sum()), g1_n=int(g1.sum()), h1_n=int(h1.sum()),
                   eci_unclassified_n=int(unclassified.sum()), eci_unclassified_net_n=int(residual.sum()))
    for side, a, f in [('base', early_b, final_b), ('trained', early_t, final_t)]:
        good, bad = ~a & f, a & ~f
        required(f.sum() - a.sum() == good.sum() - bad.sum(), f'{key} {protocol}: within-stage identity failed')
        results.update({f'{side}_p01_n': int(good.sum()), f'{side}_p10_n': int(bad.sum()),
                        f'{side}_D_pp': as_fraction(100 * int(f.sum() - a.sum()), n),
                        f'{side}_correction_rate': as_fraction(int(good.sum()), n - int(a.sum())),
                        f'{side}_harm_rate': as_fraction(int(bad.sum()), int(a.sum()))})
    for common, label, desired in [(eligible & ~early_b & ~early_t, 'correction', True),
                                    (early_b & early_t, 'harm', False)]:
        count = int(common.sum())
        before, after = (common & (final == desired) for final in (final_b, final_t))
        difference = after.astype(int) - before
        sampled_n, sampled_diff = boot.totals(common, difference)
        results.update({f'same_early_{label}_n': count,
                        f'base_same_early_{label}_rate': as_fraction(int(before.sum()), count),
                        f'trained_same_early_{label}_rate': as_fraction(int(after.sum()), count),
                        f'delta_same_early_{label}_pp': as_fraction(100 * int(difference.sum()), count)})
        results.update(interval(f'delta_same_early_{label}_pp', boot_ratio(sampled_diff, sampled_n, 100)))
    draws = boot.totals(eligible, net, delta_early, delta_late, delta_joint, both, gained, early_gain, eligible_gained,
                        *(net * group for group in in_groups))
    for metric, value, denominator, sampled, sampled_n, scale in (
        ('delta_final_pp', net, eligible, draws[1], draws[0], 100),
        ('delta_early_pp', delta_early, eligible, draws[2], draws[0], 100),
        ('delta_D_pp', delta_late, eligible, draws[3], draws[0], 100),
        ('delta_joint_pp', delta_joint, eligible, draws[4], draws[0], 100),
        ('overlap_over_gained', both, gained, draws[5], draws[6], 1),
        ('overlap_over_early_gain', both, early_gain, draws[5], draws[7], 1),
        ('overlap_given_base_early_wrong', both, eligible_gained, draws[5], draws[8], 1),
    ):
        results[metric] = as_fraction(scale * int(value.sum()), int(denominator.sum()))
        results.update(interval(metric, boot_ratio(sampled, sampled_n, scale)))
    contributions = group_rows(key, protocol, n, threshold, final_b, gained, lost, in_groups, draws[0], draws[9:])
    return results, contributions


def group_rows(key, protocol, n, threshold, final_b, gained, lost, in_groups, sampled_n, sampled_net):
    contributions = []
    for name, group, sample in zip(GROUPS, in_groups, sampled_net):
        m, correct = int(group.sum()), int((final_b & group).sum())
        pos, neg = int((gained & group).sum()), int((lost & group).sum())
        contributions.append(dict(
            **key_fields(key), protocol=protocol, base_group=name, ccr_auc_threshold=threshold, cohort_n=n,
            group_n=m, base_correct_n=correct, base_wrong_n=m - correct, gained_n=pos, lost_n=neg, net_n=pos - neg,
            correction_rate=as_fraction(pos, m - correct), harm_rate=as_fraction(neg, correct),
            gain_within_group_pp=as_fraction(100 * (pos - neg), m),
            contribution_pp=as_fraction(100 * (pos - neg), n),
            **interval('contribution_pp', boot_ratio(sample, sampled_n, 100)),
        ))
    return contributions


def common_correct(task, base, sft, grpo, boot):
    rows = []
    methods = ('base', 'sft', 'grpo')
    records = (base, sft, grpo)
    eligible = boolean(all(q.strict == q.gold and q.anchor is not None for q in trio)
                       for trio in zip(*records))
    for start in ('original', 'anchor'):
        flags = [np.array([eci(getattr(q, start), q.strict) == 1 for q in questions]) for questions in records]
        subsets = [('all_correct', eligible), ('same_eci_all_methods', eligible & (flags[0] == flags[1]) & (flags[0] == flags[2])),
                   ('base_eci0_both_trained_eci1', eligible & ~flags[0] & flags[1] & flags[2])]
        for subset, mask in subsets:
            n = int(mask.sum())
            for metric in ('eci_rate', 'ccr_mean', 'ccr_auc', 'reasoning_tokens'):
                if metric == 'eci_rate':
                    values = [flag.astype(float) for flag in flags]
                else:
                    field = 'length' if metric == 'reasoning_tokens' else metric
                    values = [np.array([getattr(q, field) if included else 0 for q, included in zip(questions, mask)])
                              for questions in records]
                sampled_n, *sampled_sums = boot.totals(mask, *(value * mask for value in values))
                result = dict(dataset=task[0], model_size=task[1], start=start, cohort=subset, n=n, metric=metric)
                for name, value in zip(methods, values):
                    result[name] = as_fraction(float(value[mask].sum()), n)
                for j, k in ((1, 0), (2, 0), (1, 2)):
                    label = f'{methods[j]}_minus_{methods[k]}'
                    result[label] = as_fraction(float((values[j] - values[k])[mask].sum()), n)
                    result.update(interval(label, boot_ratio(sampled_sums[j] - sampled_sums[k], sampled_n)))
                rows.append(result)
    return rows


def predict_increment(task, ids, base, endpoints, boot, min_event_cases):
    summaries, oof = [], []
    for start in ('anchor', 'original'):
        for population in STATES:
            pool = [i for i, q in enumerate(base) if answer_state(q.strict, q.gold) == population]
            indices = np.array([i for i in pool if base[i].anchor is not None], dtype=int)
            if population == 'invalid':
                indices = np.asarray(pool, dtype=int)
            idx = np.tile(indices, len(endpoints))
            methods = np.repeat(list(endpoints), len(indices))
            correct = boolean(endpoints[method][i].strict == base[i].gold for i, method in zip(idx, methods))
            y = (~correct if population == 'correct' else correct).astype(int)
            case = boot.index[idx]
            start_summary = dict(dataset=task[0], model_size=task[1], start=start, population=population,
                                 outcome='loss' if population == 'correct' else 'repair', pool_questions_n=len(pool),
                                 eligible_questions_n=len(indices), examples_n=len(y), positive_n=int(y.sum()),
                                 positive_cases_n=len(np.unique(case[y == 1])), negative_cases_n=len(np.unique(case[y == 0])))
            sampled_n, sampled_positive = boot.totals(np.ones(len(y)), y, indices=idx)
            count_row = dict(**start_summary, model='observed', status='counts',
                             observed_rate=as_fraction(int(y.sum()), len(y)),
                             **interval('observed_rate', boot_ratio(sampled_positive, sampled_n)))
            summaries.append(count_row)
            if population == 'invalid':
                count_row['status'] = 'invalid_base_reported_separately'
                continue
            smallest_class = min(start_summary['positive_cases_n'], start_summary['negative_cases_n'])
            if smallest_class < min_event_cases:
                count_row['status'] = 'too_few_event_cases'
                continue
            model_rows = [(base[i], getattr(base[i], start), method) for i, method in zip(idx, methods)]
            features = np.array([[int(rd.first == q.gold), rd.margin, rd.entropy, q.length, int(method == 'sft'),
                                  eci(rd, q.strict), q.endpoint_kl, q.ccr_mean, q.ccr_auc]
                                 for q, rd, method in model_rows], dtype=float)
            required(np.isfinite(features).all(), f'{task} {population}: incomplete base features')
            columns = {'difficulty': [0, 1, 2, 3, 4]}
            with_eci = columns['difficulty'][:]
            if not np.array_equal(features[:, 5], features[:, 0]):
                with_eci.append(5)
                columns['plus_eci'] = with_eci
            columns['plus_endpoint'] = with_eci + [6]
            columns['plus_mean'] = columns['plus_endpoint'] + [7]
            columns['plus_auc'] = columns['plus_endpoint'] + [8]
            n_splits = 5
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
            splits = list(splitter.split(features, y, groups=case))
            if any(not len(held) or len(np.unique(y[train])) < 2 for train, held in splits):
                count_row['status'] = 'unstable_group_folds'
                continue
            for train, held in splits:
                required(not np.intersect1d(case[train], case[held]).size, f'{task}: cases leaked between folds')
            required(np.array_equal(np.sort(np.concatenate([held for _, held in splits])), np.arange(len(y))),
                     f'{task}: out-of-fold predictions do not cover the cohort exactly once')
            count_row['status'] = 'fitted'
            model_losses = {}
            for name, selected in columns.items():
                x = features[:, selected]
                probability = np.empty(len(y))
                fold = np.empty(len(y), dtype=int)
                for k, (train, held) in enumerate(splits, 1):
                    estimator = make_pipeline(StandardScaler(), LogisticRegression(solver='lbfgs', max_iter=2000))
                    estimator.fit(x[train], y[train])
                    probability[held] = estimator.predict_proba(x[held])[:, 1]
                    fold[held] = k
                p = np.clip(probability, 1e-15, 1 - 1e-15)
                logloss = -np.where(y, np.log(p), np.log1p(-p))
                brier = (probability - y) ** 2
                model_losses[name] = (logloss, brier)
                previous = dict(plus_eci='difficulty', plus_endpoint='plus_eci' if 'plus_eci' in columns else 'difficulty',
                                plus_mean='plus_endpoint', plus_auc='plus_endpoint').get(name)
                result = dict(**start_summary, model=name, compared_to=previous, status='fitted', folds=n_splits,
                              log_loss=float(logloss.mean()), brier=float(brier.mean()))
                if previous:
                    changes = [now - before for now, before in zip(model_losses[name], model_losses[previous])]
                    metrics = ('delta_log_loss', 'delta_brier')
                    sampled = boot.totals(*changes, indices=idx)
                    for metric, values, draw in zip(metrics, changes, sampled):
                        result[metric] = float(values.mean())
                        result.update(interval(metric, boot_ratio(draw, sampled_n)))
                summaries.append(result)
                oof.extend(dict(dataset=task[0], model_size=task[1], start=start, population=population,
                                question_id=ids[i], case_id=base[i].case, method=method, model=name, fold=int(k),
                                outcome=int(target), probability=float(prob))
                           for i, method, k, target, prob in zip(idx, methods, fold, y, probability))
    return summaries, oof


def method_selection(task, base, sft, grpo, boot):
    rows, uncertainty = [], {}
    for protocol, field, mask in (
        ('strict_full', 'strict', np.ones(len(base), dtype=bool)),
        ('restored_full', 'restored', np.ones(len(base), dtype=bool)),
        ('strict_common_legal', 'strict', boolean(all(q.strict is not None for q in trio) for trio in zip(base, sft, grpo))),
    ):
        b, s, g = (boolean(getattr(q, field) == q.gold for q in questions) & mask for questions in (base, sft, grpo))
        n = int(mask.sum())
        difference = s.astype(int) - g
        sampled_n, sampled_difference = boot.totals(mask, difference)
        difference_pp = as_fraction(100 * int(difference.sum()), n)
        draws = boot_ratio(sampled_difference, sampled_n, 100)
        uncertainty[protocol] = draws
        rows.append(dict(dataset=task[0], model_size=task[1], protocol=protocol, n=n,
                         base_correct_n=int(b.sum()), sft_correct_n=int(s.sum()), grpo_correct_n=int(g.sum()),
                         sft_gain_pp=as_fraction(100 * int(s.sum() - b.sum()), n),
                         grpo_gain_pp=as_fraction(100 * int(g.sum() - b.sum()), n),
                         sft_minus_grpo_pp=difference_pp, better_method='sft' if difference_pp > 0 else
                         'grpo' if difference_pp < 0 else 'tie',
                         fixed_sft_regret_pp=max(-difference_pp, 0), fixed_grpo_regret_pp=max(difference_pp, 0),
                         **interval('sft_minus_grpo_pp', draws)))
    return rows, uncertainty


def selection_summary(rows, uncertainty):
    results = []
    for protocol, draws in uncertainty.items():
        for scope in ('both_sizes', '4b', '9b'):
            which = [i for i, r in enumerate(draws) if scope == 'both_sizes' or r[0] == scope]
            selected = [r for r in rows if r['protocol'] == protocol and (scope == 'both_sizes' or r['model_size'] == scope)]
            for method, sign in [('sft', -1), ('grpo', 1)]:
                loss = mean(r[f'fixed_{method}_regret_pp'] for r in selected)
                sample = np.maximum(sign * np.asarray([draws[i][1] for i in which]), 0).mean(axis=0)
                label = 'oracle_gain_over_fixed_pp'
                results.append(dict(protocol=protocol, scope=scope, fixed_method=method, configurations_n=len(which),
                                    oracle_gain_over_fixed_pp=loss, **interval(label, sample)))
    return results


def write_report(output, tables, repetitions, min_event_cases):
    audited = tables['p01_scoring_audit']
    strict = [r for r in tables['p04_method_comparison'] if r['protocol'] == 'strict_full']
    oracle = [r for r in tables['p04_oracle_regret'] if r['protocol'] == 'strict_full' and r['scope'] == 'both_sizes']
    fit = tables['p03_incremental_metrics']
    stable = [r for r in fit if r['start'] == 'anchor' and r['model'] == 'plus_mean' and
              r['delta_log_loss_hi'] is not None and r['delta_log_loss_hi'] < 0]
    primary = [r for r in fit if r['start'] == 'anchor' and r['model'] == 'plus_mean']
    lines = [
        '# P0 CPU 分析', '',
        f"逐题核对了 {len(audited)} 组、{sum(r['n'] for r in audited):,} 条记录，"
        f"其中 {sum(r['paired_n'] for r in audited):,} 条有首尾曲线。"
        f"区间使用 {repetitions:,} 次案件级配对 bootstrap。", '',
        '## P0.1–P0.2 评分审计和分解', '',
        '严格生成准确率以全部题目为分母。比较两种起点时固定 Base 与对照检查点都有曲线的题。'
        '统一起终点读出使用首尾的 Full 分布及冻结候选顺序。严格标签缺失时 ECI 记为缺失。'
        'LexEval 恢复只接受结论首行的合法句首选项，CCR 仍按原覆盖率报告。', '',
        '| 基座 | 首尾曲线有效题 | 原起点答对 | 统一起点答对 |',
        '| --- | ---: | ---: | ---: |',
    ]
    for row in audited:
        if row['method'] == 'base':
            lines.append(f"| {row['dataset']} {row['model_size']} | {row['paired_n']} | "
                         f"{row['start_original_correct_paired_n']} | {row['start_anchored_correct_paired_n']} |")
    lines.extend(['',
        '## P0.3 CCR 增量检验', '',
        f'基座合法错题用来估计修复，基座正确题用来估计丢失，非法输出单列。'
        f'SFT 与 GRPO 终点参与比较，每个类别至少覆盖 {min_event_cases} 个案件才进入五折。'
        '负的样本外误差差值代表加入指标后误差下降。区间基于固定折叠的样本外预测和案件重抽。', '',
        f'统一起点下，{len(primary)} 个可拟合配置中有 {len(stable)} 个的 '
        'CCR-mean 相对终点 KL 的对数损失变化区间全小于零。'
        '脚本报告逐配置结果，跨配置结论需要结合一致性与 Brier 分数判断。', '',
        '## P0.4 两法选择的可行性', '',
        '| 任务 | 规模 | SFT − GRPO（pp） | 95% 区间（pp） |',
        '| --- | --- | ---: | ---: |',
    ])
    for row in strict:
        lines.append(f"| {row['dataset']} | {row['model_size']} | {row['sft_minus_grpo_pp']:+.3f} | "
                     f"[{row['sft_minus_grpo_pp_lo']:+.3f}, {row['sft_minus_grpo_pp_hi']:+.3f}] |")
    for row in oracle:
        lines.extend(['', f"四个配置等权时，固定 {row['fixed_method'].upper()} 相对事后逐配置选优损失 "
                           f"{row['oracle_gain_over_fixed_pp']:.3f} pp。"])
    lines.extend(['', '事后选优使用同一批测试结果，给出当前配置上的潜在收益。若该收益小于各配置的抽样波动，'
                  '扩展训练矩阵的依据较弱。现有区间覆盖题目抽样波动。独立种子和留出任务需要另行验证。', '',
                  '## 输出文件', ''])
    lines.extend(f'- [{name}.csv]({name}.csv)' for name in tables)
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args, output):
    print('P0.1 读取并校验逐题缓存和冻结曲线', flush=True)
    archive, cache = args.archive.resolve(), args.cache.resolve()
    records, manifest = load_questions(archive, cache)
    thresholds = read_thresholds(args.thresholds)
    tables = defaultdict(list)
    tables['p01_sources'] = manifest
    tasks = list(dict.fromkeys(key[:2] for key in STAGES))
    all_uncertainty = defaultdict(list)
    for task in tasks:
        print(f'{task[0]} {task[1]} · P0.1 解析转移、P0.2 分解、P0.3 交叉验证、P0.4 两法比较', flush=True)
        base_key = task + ('base', 0)
        ids = sorted(records[base_key])
        base = [records[base_key][qid] for qid in ids]
        boot = CaseBootstrap([q.case for q in base], args.bootstrap_reps, SEED + (task[0] == 'lexeval'))
        checkpoints = {key: [records[key][qid] for qid in ids] for key in STAGES if key[:2] == task}
        for key, trained in checkpoints.items():
            summary, detail = audit_stage(key, dict(zip(ids, trained)), thresholds[task], boot)
            tables['p01_scoring_audit'].append(summary)
            tables['p01_questions'].extend(detail)
            stage = key[-1]
            common_stages = [checkpoints[task + (m, stage)] for m in ('sft', 'grpo', 'dpo')] if stage else [base]
            common_legal = boolean(all(q.strict is not None for q in trio) for trio in zip(base, *common_stages))
            common_curve = boolean(b.anchor is not None and t.anchor is not None for b, t in zip(base, trained))
            full = np.ones(len(base), dtype=bool)
            tables['p01_parse_transitions'].extend(parse_transitions(key, base, trained, boot))
            for protocol, mask, start, end in (
                ('strict_full', full, 'original', 'strict'),
                ('restored_full', full, 'original', 'restored'),
                ('strict_common_legal', common_legal, 'original', 'strict'),
                ('strict_curve_original', common_curve, 'original', 'strict'),
                ('strict_curve_anchored', common_curve, 'anchor', 'strict'),
                ('readout_curve_anchored', common_curve, 'anchor', 'end'),
            ):
                stats, contributions = compare(key, protocol, base, trained, mask, start, end, thresholds[task], boot)
                tables['p02_decomposition'].append(stats)
                tables['p02_group_contributions'].extend(contributions)
            # Missing anchor values enter the fixed grouping without being imputed as early mistakes.
            tables['p02_group_contributions'].extend(anchored_full_groups(key, base, trained, thresholds[task], boot))
        sft, grpo = (checkpoints[task + (method, 100)] for method in ('sft', 'grpo'))
        tables['p02_common_correct_ccr'].extend(common_correct(task, base, sft, grpo, boot))
        summaries, oof = predict_increment(task, ids, base, {'sft': sft, 'grpo': grpo}, boot, args.min_event_cases)
        tables['p03_incremental_metrics'].extend(summaries)
        tables['p03_out_of_fold'].extend(oof)
        choice, uncertainty = method_selection(task, base, sft, grpo, boot)
        tables['p04_method_comparison'].extend(choice)
        for protocol, draws in uncertainty.items():
            all_uncertainty[protocol].append((task[1], draws))
    tables['p04_oracle_regret'] = selection_summary(tables['p04_method_comparison'], all_uncertainty)
    for name, rows in tables.items():
        if rows:
            write_csv(output / f'{name}.csv', rows)
    write_report(output, {k: v for k, v in tables.items() if v}, args.bootstrap_reps, args.min_event_cases)


def anchored_full_groups(key, base, trained, threshold, boot):
    n = len(base)
    b, t = (boolean(q.strict == q.gold for q in records) for records in (base, trained))
    labels = np.asarray([zone(eci(q.anchor, q.strict), q.ccr_auc, threshold) for q in base])
    net = t.astype(int) - b
    masks = [labels == name for name in GROUPS]
    sampled_n, *samples = boot.totals(np.ones(n), *(net * mask for mask in masks))
    outputs = group_rows(key, 'strict_anchored_with_missing', n, threshold, b, ~b & t, b & ~t,
                         masks, sampled_n, samples)
    required(sum(r['net_n'] for r in outputs) == net.sum(), f'{key}: anchored full group totals failed')
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE, help='Directory containing the frozen runs/ tree')
    parser.add_argument('--cache', type=Path, default=RUN, help='Directory containing measurement_questions.jsonl')
    parser.add_argument('--thresholds', type=Path, default=THRESHOLDS, help='Frozen base-dev threshold CSV')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/research-p0', help='New output directory')
    parser.add_argument('--bootstrap-reps', type=int, default=5000, help='Case bootstrap repetitions')
    parser.add_argument('--min-event-cases', type=int, default=10, help='Minimum unique cases for each outcome class')
    args = parser.parse_args()
    if args.bootstrap_reps < 1 or args.min_event_cases < 5:
        parser.error('--bootstrap-reps must be positive and --min-event-cases must be at least 5')
    output = args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f'output already exists: {output}. Choose a new --output directory.')
    with threadpool_limits(limits=1):
        run(args, output)
    print(f'完成：{output / "REPORT.md"}')


if __name__ == '__main__':
    main()

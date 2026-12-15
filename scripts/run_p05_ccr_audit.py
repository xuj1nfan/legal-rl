"""Audit CCR and signed gold support by final correctness using frozen CPU-readable P0 data."""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from legal_rl.structure import MARKERS
from scripts.run_research_p0 import CaseBootstrap, SEED, answer_state, as_fraction, boot_ratio, interval, parse_answer
from scripts.section3_offline_data import (
    ARCHIVE, ENDPOINTS, ROOT, RUN, csv_rows, jsonl, measurements, original_rollout, required, write_csv,
)

P0 = ROOT / 'runs/research-p0'
METHODS = ('base', 'sft', 'grpo')
EXPECTED = {('slja', '4b'): (747, 36), ('slja', '9b'): (769, 13),
            ('lexeval', '4b'): (548, 46), ('lexeval', '9b'): (533, 45)}
KEYS = tuple(key for key in ENDPOINTS if key[2] in METHODS)
REPS = 5000
MIN_N = 5
EPS = 1e-12
REPORT = 'P05_ccr_correctness_audit.md'
CORRECT = 'correct'
WRONG = 'legal_wrong'
TRIPLE = 'three_way'
SUBTYPE_SLICES = ('jointly_fixed', 'all_sft_fixed', 'all_grpo_fixed')
SUBTYPES = ('A', 'B', 'unknown')
PAIRS = (('sft', 'base', 1), ('grpo', 'base', -1), ('sft', 'grpo', 1))
METRICS = ('ccr_mean', 'ccr_auc', 'length', 'delta_gold_mean', 'delta_gold_end',
           'full_gold_probability_change', 'full_gold_log_change', 'full_gold_log_mean', 'full_gold_probability_mean')


def index_csv(path, key, keep=lambda row: True):
    output = {}
    for row in csv_rows(path):
        if keep(row):
            identity = key(row)
            required(identity not in output, f'{path}: duplicate {identity}')
            output[identity] = row
    return output


def stage_key(row):
    return (row['dataset'], row['model_size'], row['method'], int(row['milestone']))


def number(value):
    return None if value == 'NA' else float(value)


def matches(a, b):
    return a is b if a is None or b is None else math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def task_name(task):
    return f'{"SLJA" if task[0] == "slja" else "LexEval"} {task[1].upper()}'


def scope_definitions(states):
    b, s, g = (states[m] for m in METHODS)
    sft_only = (b == WRONG) & (s == CORRECT) & (g != CORRECT)
    grpo_only = (b == WRONG) & (g == CORRECT) & (s != CORRECT)
    return (
        ('always_correct', TRIPLE, (b == CORRECT) & (s == CORRECT) & (g == CORRECT), METHODS),
        ('jointly_fixed', TRIPLE, (b == WRONG) & (s == CORRECT) & (g == CORRECT), METHODS),
        ('sft_only_fixed', 'base_sft', sft_only, ('base', 'sft')),
        ('sft_only_fixed', TRIPLE, sft_only, METHODS),
        ('grpo_only_fixed', 'base_grpo', grpo_only, ('base', 'grpo')),
        ('grpo_only_fixed', TRIPLE, grpo_only, METHODS),
        ('all_sft_fixed', 'base_sft', (b == WRONG) & (s == CORRECT), ('base', 'sft')),
        ('all_grpo_fixed', 'base_grpo', (b == WRONG) & (g == CORRECT), ('base', 'grpo')),
        ('jointly_still_wrong', TRIPLE, (b == WRONG) & (s == WRONG) & (g == WRONG), METHODS),
        ('sft_still_wrong', 'base_sft', (b == WRONG) & (s == WRONG), ('base', 'sft')),
        ('grpo_still_wrong', 'base_grpo', (b == WRONG) & (g == WRONG), ('base', 'grpo')),
    )


def cohorts(states, valid):
    return {(name, mode): (eligible, eligible & np.logical_and.reduce([valid[m] for m in need]))
            for name, mode, eligible, need in scope_definitions(states)}


def p0_inputs(p0):
    def is_endpoint(row):
        return stage_key(row) in KEYS

    sources = index_csv(p0 / 'p01_sources.csv', stage_key, is_endpoint)
    questions = {key: {} for key in KEYS}
    indexed = index_csv(p0 / 'p01_questions.csv', lambda r: (stage_key(r), r['question_id']), is_endpoint)
    for (key, qid), row in indexed.items():
        questions[key][qid] = row
    transitions = index_csv(p0 / 'p01_parse_transitions.csv',
                            lambda r: (stage_key(r), r['base_status'], r['trained_status']),
                            lambda r: is_endpoint(r) and r['protocol'] == 'strict')
    common = index_csv(p0 / 'p02_common_correct_ccr.csv', lambda r: (r['dataset'], r['model_size']),
                       lambda r: r['start'] == 'anchor' and r['cohort'] == 'all_correct' and r['metric'] == 'ccr_mean')
    required(sources.keys() == questions.keys() and common.keys() == EXPECTED.keys(),
             'P0 endpoint sources or common-correct rows are incomplete')
    return sources, questions, transitions, common


def reconcile(questions, frozen, transitions, common):
    panels, counts, discrepancies = {}, [], []
    for task, expected in EXPECTED.items():
        keys = {m: (*task, m, 0 if m == 'base' else 100) for m in METHODS}
        b = questions[keys['base']]
        ids = sorted(b)
        has_id_mismatch = False
        for method, key in keys.items():
            for source, index, reference in (
                ('P01 和冻结缓存', questions[key], frozen[key]),
                ('检查点和 P01 基座', questions[key], b),
            ):
                for label, difference in [('前者独有', index.keys() - reference.keys()),
                                          ('后者独有', reference.keys() - index.keys())]:
                    if difference:
                        has_id_mismatch = True
                        discrepancies.append(f'{task_name(task)} / {method} / {source} / {label}题号：'
                                             + ', '.join(sorted(difference)) + '。')
        if has_id_mismatch:
            continue
        states = {m: np.array([questions[key][q]['strict_status'] for q in ids]) for m, key in keys.items()}
        valid = {m: np.array([questions[key][q]['curve_valid'] == 'True' for q in ids]) for m, key in keys.items()}
        frozen_state, frozen_valid = {}, {}
        for name, key in keys.items():
            values = [frozen[key][q] for q in ids]
            frozen_state[name] = np.array([answer_state(r['prediction'], r['answer']) for r in values])
            frozen_valid[name] = np.array([r['CCR_mean'] is not None and r['CCR_AUC'] is not None for r in values])
            for i, q in enumerate(ids):
                row, saved = questions[key][q], frozen[key][q]
                if not (row['case_id'] == saved['case_id'] == b[q]['case_id'] and
                        row['gold'] == saved['answer'] == b[q]['gold'] and
                        row['strict'] == (saved['prediction'] if saved['prediction'] is not None else 'NA') and
                        states[name][i] == frozen_state[name][i] and valid[name][i] == frozen_valid[name][i]):
                    discrepancies.append(f'{task_name(task)} / {name} / {q}：P01 与冻结缓存的案件、金标、严格标签或 CCR 有效性不一致。')
            actual = Counter(zip(states['base'], states[name]))
            for left in ('correct', 'legal_wrong', 'invalid'):
                for right in ('correct', 'legal_wrong', 'invalid'):
                    ref = int(transitions[key, left, right]['n'])
                    if actual[left, right] != ref:
                        cell = ', '.join(q for q, a, b_ in zip(ids, states['base'], states[name]) if (a, b_) == (left, right))
                        discrepancies.append(f'{task_name(task)} / {name}：P01 转移 {left} → {right} 为 '
                                             f'{ref}，逐题重建为 {actual[left, right]}。该格题号：{cell or "无"}。')
        slices = cohorts(states, valid)
        references = cohorts(frozen_state, frozen_valid)
        for name, target in zip(('always_correct', 'jointly_fixed'), expected):
            eligible, included = slices[name, TRIPLE]
            ref = references[name, TRIPLE][1]
            observed = int(included.sum())
            counts.append(dict(task=task, cohort=name, expected=target, observed=observed,
                               status_eligible=int(eligible.sum()), frozen_observed=int(ref.sum())))
            needs_p02 = name == 'always_correct' and observed != int(common[task]['n'])
            if observed != target or needs_p02 or not np.array_equal(included, ref):
                discrepancies.append(f'{task_name(task)} / {name}：预期 {target}，P01 重建 {observed}，冻结缓存重建 {int(ref.sum())}。')
                for index, q in enumerate(ids):
                    failed = [m for m in METHODS if not valid[m][index]]
                    if included[index] != ref[index]:
                        discrepancies.append(f'{q}：两份来源的切片归属不同，缺失曲线的检查点为 {", ".join(failed) or "无"}。')
                    elif eligible[index] and failed:
                        reason = ', '.join(f'{m}={questions[keys[m]][q]["curve_status"]}' for m in failed)
                        discrepancies.append(f'{q}：满足正误口径，因曲线无效排除（{reason}）。')
                    elif name == 'jointly_fixed' and states['base'][index] == 'invalid' and all(
                            states[m][index] == CORRECT for m in ('sft', 'grpo')):
                        discrepancies.append(f'{q}：基座严格解析失败，按合法答错口径排除。')
                if observed != target and np.array_equal(included, ref):
                    discrepancies.append('预期给出了总数。实际纳入题号为 ' +
                                         ', '.join(q for q, keep in zip(ids, included) if keep) + '。')
        panels[task] = (keys, ids, states, valid, slices)
    return panels, counts, discrepancies


def integrate(t, values):
    """Use the literal-token trapezoids in legal_rl.process_metrics.integrate without importing the model stack."""
    return float(np.dot(np.diff(t), (values[:-1] + values[1:]) / 2))


def gold_values(curve, gold, n_labels, arm):
    p_key, log_key = f'p_{arm}', f'log_p_{arm}'
    probabilities, logarithms, clips, sources = [], [], 0, Counter()
    for node in curve:
        prob, logs = node.get(p_key), node.get(log_key)
        if prob is None and logs is None:
            sources['missing'] += 1
            continue
        if prob is not None:
            p = np.asarray(prob, dtype=float)
            required(p.shape == (n_labels,) and np.all(np.isfinite(p) & (p >= 0) & (p <= 1)) and
                     math.isclose(float(p.sum()), 1, rel_tol=1e-10, abs_tol=1e-12), f'Invalid {p_key} distribution')
        if logs is not None:
            values = np.asarray(logs, dtype=float)
            required(values.shape == (n_labels,) and np.all(values <= 0) and
                     math.isclose(float(np.exp(values).sum()), 1, rel_tol=1e-10, abs_tol=1e-12),
                     f'Invalid {log_key} distribution')
            if prob is not None:
                required(np.allclose(p, np.exp(values), rtol=1e-10, atol=1e-12), f'{p_key} and {log_key} disagree')
            value, log_value = (float(p[gold]) if prob is not None else float(np.exp(values[gold]))), float(values[gold])
            required(math.isfinite(log_value), f'{log_key}: nonfinite stored gold log probability')
            sources['log_probability'] += 1
        else:
            value = float(p[gold])
            clips += value == 0
            log_value = math.log(EPS if value == 0 else value)
            sources['probability'] += 1
        probabilities.append(value)
        logarithms.append(log_value)
    if len(probabilities) != len(curve):
        return None, None, clips, sources
    return np.asarray(probabilities), np.asarray(logarithms), clips, sources


def read_curve(key, raw, row, cached):
    qid, gold, labels = raw['question_id'], raw['answer'], tuple(raw['labels'])
    ref = (key, qid)
    strict, restored, parse_status = parse_answer(raw, key[0])
    required(raw['case_id'] == row['case_id'] == cached['case_id'] and row['gold'] == gold == cached['answer'] and
             gold in labels and len(set(labels)) == len(labels) and strict == cached['prediction'] == raw['prediction'] and
             row['strict_status'] == answer_state(strict, gold) and row['parse_status'] == parse_status and
             row['strict'] == (strict if strict is not None else 'NA') and
             row['restored'] == (restored if restored is not None else 'NA') and
             row['curve_status'] == cached['ccr_status'] == raw['ccr_status'] and
             raw['scoring_anchor'] == f'[{MARKERS["final"]}]' and raw['candidate_protocol'] == 'fixed-verbalizer-v2' and
             raw['CCR_temperature'] == 1.5 and not raw['length_norm'] and
             raw['candidate_verbalizers'] == [f' {label}' for label in labels],
             f'{ref}: P01/cache/archive identity or scoring protocol disagrees')
    length = cached['reasoning_tokens']
    required(matches(number(row['reasoning_tokens']), length), f'{ref}: length differs from P01')
    curve = raw.get('CCR_curve')
    result = dict(length=length, curve_valid=bool(curve), curve_status=row['curve_status'],
                  ccr_mean=None, ccr_auc=None, delta_gold_mean=None, delta_gold_end=None, p_full_t0=None, p_full_tL=None,
                  full_gold_probability_change=None, full_gold_log_change=None, full_gold_log_mean=None,
                  full_gold_probability_mean=None, knots=0, full_zero_clips=0, blocked_zero_clips=0,
                  signed_gold_available=False)
    required(bool(curve) == (row['curve_valid'] == 'True'), f'{ref}: P01 curve availability differs')
    if not curve:
        required(cached['CCR_AUC'] is None and cached['CCR_mean'] is None and row['start_anchored'] == 'NA',
                 f'{ref}: missing curve has cached readout')
        return result, Counter()
    t = np.asarray([node['t'] for node in curve], dtype=int)
    distance = np.asarray([node['d'] for node in curve], dtype=float)
    required(all(type(node['t']) is int for node in curve) and t[0] == 0 and t[-1] == length and length > 0 and
             np.all(np.diff(t) > 0) and np.all(np.isfinite(distance) & (distance >= 0)),
             f'{ref}: invalid CCR nodes or token offsets')
    auc = integrate(t, distance)
    ccr_mean = auc / length
    required(all(matches(value, cached[archive_name]) and matches(value, raw[archive_name]) and
                 matches(value, number(row[p01_name])) for value, archive_name, p01_name in
                 ((auc, 'CCR_AUC', 'ccr_auc'), (ccr_mean, 'CCR_mean', 'ccr_mean'))),
             f'{ref}: integrated CCR disagrees with archive, cache or P01')
    gold_index = labels.index(gold)
    p, log_full, full_clips, full_fields = gold_values(curve, gold_index, len(labels), 'full')
    _, log_blocked, blocked_clips, blocked_fields = gold_values(curve, gold_index, len(labels), 'blocked')
    evidence = Counter(curves=1, nodes=len(curve), full_zero_clips=full_clips, blocked_zero_clips=blocked_clips)
    for name, fields in [('full', full_fields), ('blocked', blocked_fields)]:
        evidence.update({f'{name}_{field}_nodes': n for field, n in fields.items()})
    result.update(ccr_auc=auc, ccr_mean=ccr_mean, knots=len(curve), full_zero_clips=full_clips,
                  blocked_zero_clips=blocked_clips)
    if p is not None:
        first_node, last_node = curve[0], curve[-1]
        first = first_node.get('p_full') if first_node.get('p_full') is not None else first_node['log_p_full']
        last = last_node.get('p_full') if last_node.get('p_full') is not None else last_node['log_p_full']
        required(labels[int(np.argmax(first))] == row['start_anchored'] and labels[int(np.argmax(last))] == row['end_anchored'],
                 f'{ref}: anchored t=0 or t=L disagrees with P01')
        result.update(p_full_t0=float(p[0]), p_full_tL=float(p[-1]), full_gold_probability_change=float(p[-1] - p[0]),
                      full_gold_log_change=float(log_full[-1] - log_full[0]),
                      full_gold_log_mean=integrate(t, log_full) / length, full_gold_probability_mean=integrate(t, p) / length)
    if log_full is not None and log_blocked is not None:
        signed = log_full - log_blocked
        required(matches(float(signed[0]), 0.0), f'{ref}: Full and Blocked differ on the empty prefix')
        result.update(delta_gold_mean=integrate(t, signed) / length, delta_gold_end=float(signed[-1]),
                      signed_gold_available=True)
        evidence['signed_curves'] += 1
    return result, evidence


def audit_archive(archive, sources, questions, frozen):
    all_curves, audit, identity = {}, [], {}
    for key in KEYS:
        evidence, data = Counter(), {}
        path = original_rollout(archive, key)
        source = sources[key]
        rel = path.relative_to(archive)
        required(Path(source['source']).parts[-len(rel.parts):] == rel.parts, f'{key}: archive path differs from P01')
        for raw in jsonl(path):
            q = raw['question_id']
            required(q in questions[key] and q not in data and raw['checkpoint'] == source['checkpoint'],
                     f'{key} / {q}: unexpected question or checkpoint')
            record = (raw['case_id'], raw['answer'], tuple(raw['labels']))
            required(identity.setdefault((key[0], q), record) == record, f'{key} / {q}: candidate order changed')
            details, fields = read_curve(key, raw, questions[key][q], frozen[key][q])
            data[q] = details
            evidence.update(fields)
            evidence['missing_curves'] += not details['curve_valid']
        required(data.keys() == questions[key].keys() and len(data) == int(source['rows']),
                 f'{key}: source file rows disagree with P01')
        all_curves[key] = data
        audit.append(dict(dataset=key[0], model_size=key[1], method=key[2], milestone=key[3],
                          rows=len(data), **dict(evidence)))
    return all_curves, audit


def paired_summary(values, cohort, valid, boot):
    out = {}
    for left, right, sign in PAIRS:
        prefix = f'{left}_minus_{right}'
        paired = cohort & valid[left] & valid[right]
        for metric in ('ccr_mean', 'delta_gold_mean', 'delta_gold_end', 'length'):
            a, b = values[left][metric], values[right][metric]
            ids = np.flatnonzero(paired & np.isfinite(a) & np.isfinite(b))
            delta = a[ids] - b[ids]
            n = len(ids)
            n_cases = int(len(np.unique(boot.index[ids])))
            name = f'{prefix}_{metric}'
            out.update({name: float(delta.mean()) if n else None, f'{name}_n': n, f'{name}_cases_n': n_cases,
                        f'{name}_ci_status': 'ok' if n_cases >= MIN_N else 'N<5' if n < MIN_N else 'cases<5'})
            direction = f'{left}_{"gt" if sign > 0 else "lt"}_{right}_ccr_mean'
            if metric == 'ccr_mean':
                count = int((sign * delta > 0).sum())
                out.update({f'{direction}_n': n, f'{direction}_count': count, direction: as_fraction(count, n)})
            if n_cases >= MIN_N:
                sampled_n, sampled_sum = boot.totals(np.ones(n), delta, indices=ids)
                out.update(interval(name, boot_ratio(sampled_sum, sampled_n)))
            else:
                out.update({f'{name}_lo': None, f'{name}_hi': None, f'{name}_bootstrap_n': 0})
    return out


def summarize(task, name, mode, eligible, selected, values, valid, boot):
    n = int(selected.sum())
    n_eligible = int(eligible.sum())
    row = dict(dataset=task[0], model_size=task[1], slice=name, coverage_mode=mode, n=n, status_eligible_n=n_eligible,
               coverage=as_fraction(n, n_eligible), cases_n=len(np.unique(boot.index[selected])),
               sample_flag='N<5' if n < MIN_N else 'ok')
    for method in METHODS:
        measured = selected & valid[method]
        row[f'{method}_ccr_n'] = int(measured.sum())
        row[f'{method}_coverage'] = as_fraction(int(measured.sum()), n)
        for metric in METRICS:
            column = values[method][metric]
            available = column[measured & np.isfinite(column)]
            prefix = f'{method}_{metric}'
            row[f'{prefix}_n'] = len(available)
            row[f'{prefix}_avg'] = float(available.mean()) if len(available) else None
            row[f'{prefix}_median'] = float(np.median(available)) if len(available) else None
            if metric in ('delta_gold_mean', 'delta_gold_end'):
                count = int((available < 0).sum())
                row[f'{prefix}_negative_n'] = count
                row[f'{prefix}_negative_rate'] = as_fraction(count, len(available))
    row.update(paired_summary(values, selected, valid, boot))
    for metric in ('ccr_mean', 'delta_gold_mean', 'length'):
        direct, first, second = (row[f'{pair}_{metric}'] for pair in ('sft_minus_grpo', 'sft_minus_base', 'grpo_minus_base'))
        if n and all(row[f'{pair}_{metric}_n'] == n for pair in ('sft_minus_grpo', 'sft_minus_base', 'grpo_minus_base')):
            required(matches(direct, first - second), f'{task} / {name} / {metric}: paired contrasts fail to add up')
    return row


def baseline_length_contrast(values, method, metric, fixed, wrong, boot):
    """Compare paired changes while adjusting for initial CCR and initial/change log length."""
    base, trained = values['base'], values[method]
    mask = (fixed | wrong) & np.isfinite(base[metric]) & np.isfinite(trained[metric])
    idx = np.flatnonzero(mask)
    y = (trained[metric] - base[metric])[idx]
    fixed_rows, wrong_rows = fixed[idx], wrong[idx]
    n_fixed, n_wrong = (int(x.sum()) for x in (fixed_rows, wrong_rows))
    out = dict(metric=metric, fixed_n=n_fixed, still_wrong_n=n_wrong,
               fixed_base_ccr_mean=float(base['ccr_mean'][idx][fixed_rows].mean()) if n_fixed else None,
               still_wrong_base_ccr_mean=float(base['ccr_mean'][idx][wrong_rows].mean()) if n_wrong else None,
               fixed_change=float(y[fixed_rows].mean()) if n_fixed else None,
               still_wrong_change=float(y[wrong_rows].mean()) if n_wrong else None,
               raw_fixed_minus_wrong=None, adjusted_fixed_minus_wrong=None, adjusted_status='too_few_cases')
    if n_fixed and n_wrong:
        out['raw_fixed_minus_wrong'] = out['fixed_change'] - out['still_wrong_change']
    if min(len(np.unique(boot.index[idx][group])) for group in (fixed_rows, wrong_rows)) < MIN_N:
        return out
    nf, nw, yf, yw = boot.totals(fixed_rows, wrong_rows, y * fixed_rows, y * wrong_rows, indices=idx)
    out.update(interval('raw_fixed_minus_wrong', boot_ratio(yf, nf) - boot_ratio(yw, nw)))
    log_base = np.log(base['length'][idx])
    controls = np.column_stack((base['ccr_mean'][idx], log_base, np.log(trained['length'][idx]) - log_base))
    scale = controls.std(axis=0)
    if np.any(scale == 0):
        out['adjusted_status'] = 'constant_covariate'
        return out
    x = np.column_stack((np.ones(len(idx)), fixed_rows.astype(float), (controls - controls.mean(axis=0)) / scale))
    if np.linalg.matrix_rank(x) < x.shape[1]:
        out['adjusted_status'] = 'rank_deficient'
        return out
    out['adjusted_fixed_minus_wrong'] = float(np.linalg.lstsq(x, y, rcond=None)[0][1])
    p = x.shape[1]
    xtx = (x[:, :, None] * x[:, None, :]).reshape(len(x), p * p)
    xty = x * y[:, None]
    stats = boot.totals(*xtx.T, *xty.T, indices=idx).T
    lhs, rhs = stats[:, :p*p].reshape(REPS, p, p), stats[:, p*p:, None]
    usable = (nf > 0) & (nw > 0) & (np.linalg.cond(lhs) < 1e10)
    coefficients = np.linalg.solve(lhs[usable], rhs[usable])[:, 1, 0]
    out.update(interval('adjusted_fixed_minus_wrong', coefficients))
    out['adjusted_status'] = 'ok' if usable.any() else 'no_full_rank_resamples'
    return out


def analyze(panels, questions, curves, common):
    detail, summaries, subtypes, contrasts = [], [], [], []
    for task, (keys, ids, states, valid, slices) in panels.items():
        print(f'{task_name(task)}：计算切片与 {REPS:,} 次案件级重抽样', flush=True)
        observed = {m: [curves[key][q] for q in ids] for m, key in keys.items()}
        values = {m: {metric: np.array([r[metric] for r in observed[m]], dtype=float) for metric in METRICS}
                  for m in METHODS}
        base = [questions[keys['base']][q] for q in ids]
        boot = CaseBootstrap([q['case_id'] for q in base], REPS, SEED + (task[0] == 'lexeval'))
        subtypes_for_task = []
        for i, q in enumerate(base):
            start = q['start_anchored']
            start_correct = None if start == 'NA' else int(start == q['gold'])
            subtype = ('unknown' if start_correct is None else 'A' if start_correct else 'B') if (
                states['base'][i] == WRONG) else 'not_applicable'
            subtypes_for_task.append(subtype)
            row = dict(dataset=task[0], model_size=task[1], question_id=ids[i], case_id=q['case_id'], gold=q['gold'],
                       base_unif_t0_correct=start_correct, subtype=subtype)
            for method, key in keys.items():
                prefix = questions[key][ids[i]]
                row.update({f'{method}_strict_status': prefix['strict_status'],
                            f'{method}_strict_label': prefix['strict'],
                            f'{method}_start_anchored': prefix['start_anchored']})
                row.update({f'{method}_{field}': v for field, v in observed[method][i].items()})
            for (name, mode), (eligible, included) in slices.items():
                row[f'{name}_{mode}_status_eligible'] = bool(eligible[i])
                row[f'{name}_{mode}'] = bool(included[i])
            detail.append(row)
        assignments = np.array(subtypes_for_task)
        for (name, mode), (eligible, mask) in slices.items():
            row = summarize(task, name, mode, eligible, mask, values, valid, boot)
            summaries.append(row)
            if name == 'always_correct':
                ref = common[task]
                required(all(matches(row[f'{m}_ccr_mean_avg'], float(ref[m])) for m in METHODS),
                         f'{task}: always-correct means do not reproduce P02')
                for a, b, _ in PAIRS:
                    field = f'{a}_minus_{b}'
                    required(all(matches(row[f'{field}_ccr_mean{suffix}'], float(ref[f'{field}{suffix}']))
                                 for suffix in ('', '_lo', '_hi')),
                             f'{task}: always-correct interval does not reproduce P02')
            if name in SUBTYPE_SLICES:
                subtype_n = 0
                for subtype in SUBTYPES:
                    selected = assignments == subtype
                    part = summarize(task, name, mode, eligible & selected, mask & selected, values, valid, boot)
                    part.update(subtype=subtype, slice_n=row['n'], share_within_slice=as_fraction(part['n'], row['n']))
                    subtype_n += part['n']
                    subtypes.append(part)
                required(subtype_n == row['n'], f'{task} / {name}: subtypes do not partition the cohort')
        joint_fixed = slices['jointly_fixed', TRIPLE][1]
        joint_wrong = slices['jointly_still_wrong', TRIPLE][1]
        for method in ('sft', 'grpo'):
            method_fixed = slices[f'all_{method}_fixed', f'base_{method}'][1]
            method_wrong = slices[f'{method}_still_wrong', f'base_{method}'][1]
            for scope, fixed, wrong in [('joint', joint_fixed, joint_wrong), ('method_specific', method_fixed, method_wrong)]:
                for metric in ('ccr_mean', 'delta_gold_mean'):
                    contrasts.append(dict(dataset=task[0], model_size=task[1], scope=scope, method=method,
                                          **baseline_length_contrast(values, method, metric, fixed, wrong, boot)))
    return detail, subtypes, summaries, contrasts


def table(lines, header, rows):
    lines.extend(['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join('---' for _ in header) + ' |'])
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    lines.append('')


def fmt(value, digits=3, signed=False):
    if value is None:
        return '—'
    sign = '+' if signed else ''
    return format(value, f'{sign}.{digits}f')


def effect(row, field, digits=3):
    value = row.get(field)
    if value is None:
        return '—'
    lo, hi = row.get(f'{field}_lo'), row.get(f'{field}_hi')
    point = fmt(value, digits, signed=True)
    if lo is None or hi is None:
        return point + ('（N<5）' if row.get(f'{field}_ci_status') == 'N<5' else '（无区间）')
    return f'{point} [{fmt(lo, digits)}, {fmt(hi, digits)}]'


def method_values(row, suffix, digits=3):
    return ' / '.join(fmt(row[f'{method}_{suffix}'], digits) for method in METHODS)


def write_report(path, counts, audit, subtypes, summaries, contrasts):
    fields = Counter()
    for row in audit:
        fields.update({k: v for k, v in row.items() if k not in ('dataset', 'model_size', 'method', 'milestone')})
    lines = ['# P05 正误切片与 CCR 核验', '', '## 基线计数与曲线字段', '']
    table(lines, ('配置', '始终正确 实际 / 预期', '共同纠正 实际 / 预期'), (
        (task_name(task), *(f"{row['observed']} / {row['expected']}" for row in counts if row['task'] == task))
        for task in EXPECTED))
    lines.extend([
        '四个配置的两类基线计数与预期一致，逐题状态重现了 P01 严格解析转移。',
        '始终正确切片的 CCR-mean 及配对区间复现了 P02。', '',
        f"扫描 {fields['rows']:,} 条 Base/SFT/GRPO 记录，得到 {fields['curves']:,} 条有效曲线、"
        f"{fields['nodes']:,} 个节点，其中 {fields['signed_curves']:,} 条曲线可以完整计算有符号差。",
        f"Full 与 Blocked 概率节点分别为 {fields['full_probability_nodes']:,} 和 "
        f"{fields['blocked_probability_nodes']:,}，存储对数概率节点分别为 "
        f"{fields['full_log_probability_nodes']:,} 和 {fields['blocked_log_probability_nodes']:,}。"
        f"金标零概率分别截断 {fields['full_zero_clips']:,} 和 {fields['blocked_zero_clips']:,} 次（ε={EPS:g}）。",
        f"有效曲线内缺失 Full / Blocked 的节点为 {fields['full_missing_nodes']:,} / "
        f"{fields['blocked_missing_nodes']:,}。各曲线按真实词元间隔复算 CCR，首尾分别对应 0 和 L。", '',
        '配对区间使用 5,000 次原案重抽。每个差值使用两端均有该指标的题，分母见 CSV。少于 5 题或 5 个独立案件的对照仅报告点估计。', '',
        '## 核验 1 · 统一起点的错因拆解', '',
        'A 表示基座统一起点正确、最终合法答错。B 表示基座统一起点和最终都错。Δ 列为 SFT−Base / GRPO−Base 的 CCR-mean 点估计。', '',
    ])
    subtype_rows = {(r['dataset'], r['model_size'], r['slice'], r['subtype']): r for r in subtypes}
    rows = []
    for task in EXPECTED:
        for name in SUBTYPE_SLICES:
            a, b, u = (subtype_rows[(*task, name, subtype)] for subtype in SUBTYPES)
            effect_text = [' / '.join(fmt(r[f'{method}_minus_base_ccr_mean'], signed=True) for method in ('sft', 'grpo'))
                           + ('（N<5）' if r['n'] < MIN_N else '') for r in (a, b)]
            rows.append((task_name(task), name, a['slice_n'], a['n'], b['n'], u['n'], *effect_text))
    table(lines, ('配置', '切片', 'N', 'A', 'B', '未知', 'A Δ', 'B Δ'), rows)
    joint_a = sum(r['n'] for r in subtypes if r['subtype'] == 'A' and r['slice'] == 'jointly_fixed')
    joint_n = sum(r['n'] for r in subtypes if r['slice'] == 'jointly_fixed')
    unknown = sum(r['n'] for r in subtypes if r['slice'] == 'jointly_fixed' and r['subtype'] == 'unknown')
    lines.extend([f'共同纠正题中 {joint_a}/{joint_n} 道的基座起点已经正确，未知 {unknown} 道。'
                  'SLJA 两种规模的 A 类共同纠正题上，两法的 CCR-mean 均下降，B 类的 SFT 均上升，GRPO 变化接近零。', '',
                  '## 核验 2 · 有符号金标支持与仍错对照', '',
                  '三元组按 Base / SFT / GRPO 排列。δ̄ 为按真实词元间隔平均的 log P(Full)−log P(Blocked)，'
                  'δ末为终点差值。正值表示完整推理条件给金标更高的概率。', ''])
    lookup = {(r['dataset'], r['model_size'], r['slice'], r['coverage_mode']): r for r in summaries}
    rows = []
    for task in EXPECTED:
        for name, mode in [('always_correct', TRIPLE), ('jointly_fixed', TRIPLE), ('jointly_still_wrong', TRIPLE),
                           ('sft_still_wrong', 'base_sft'), ('grpo_still_wrong', 'base_grpo')]:
            r = lookup[(*task, name, mode)]
            rows.append((task_name(task), name, f"{r['n']}" + ('（N<5）' if r['n'] < MIN_N else ''),
                         method_values(r, 'ccr_mean_avg'), method_values(r, 'delta_gold_mean_avg'),
                         method_values(r, 'delta_gold_end_avg'), method_values(r, 'length_avg', 1)))
    table(lines, ('配置', '切片', 'N', 'CCR-mean', 'δ̄', 'δ末', 'L'), rows)
    slja_n = [lookup[(*task, 'jointly_still_wrong', TRIPLE)]['n'] for task in EXPECTED if task[0] == 'slja']
    lexeval_n = [lookup[(*task, 'jointly_still_wrong', TRIPLE)]['n'] for task in EXPECTED if task[0] == 'lexeval']
    lines.extend([f"SLJA 共同纠正题的有符号支持差在两法训练后均上移，但共同仍错题只有 {slja_n[0]} 和 {slja_n[1]} 道，"
                  "用这些对照判断均值回归的能力有限。"
                  f"LexEval 的共同仍错组分别有 {lexeval_n[0]} 和 {lexeval_n[1]} 道，两法 CCR-mean 都上升，"
                  "而平均有符号支持差更负。", '',
                  '### 控制基座 CCR 和长度后的纠正组对照', '',
                  '以逐题变化为因变量，调整基座 CCR-mean、log(基座 L) 与 log(训练后 L / 基座 L)。'
                  '区间由每次案件重抽重新拟合得到。系数表示纠正组相对仍错组的变化差。', ''])
    visible = [r for r in contrasts if r['scope'] == 'joint' and r['metric'] == 'ccr_mean']
    signed = {(r['dataset'], r['model_size'], r['method']): r for r in contrasts
              if r['scope'] == 'joint' and r['metric'] == 'delta_gold_mean'}
    table(lines, ('配置', '方法', '纠正 / 仍错 N', '基座 CCR 纠正 / 仍错', 'CCR-mean 原始差',
                  'CCR-mean 调整差 [95% CI]', 'δ̄ 调整差 [95% CI]'), (
        (task_name((r['dataset'], r['model_size'])), r['method'].upper(), f"{r['fixed_n']} / {r['still_wrong_n']}",
         f"{fmt(r['fixed_base_ccr_mean'])} / {fmt(r['still_wrong_base_ccr_mean'])}", fmt(r['raw_fixed_minus_wrong'], signed=True),
         effect(r, 'adjusted_fixed_minus_wrong'), effect(signed[r['dataset'], r['model_size'], r['method']], 'adjusted_fixed_minus_wrong'))
        for r in visible))
    est = sum(r['adjusted_status'] == 'ok' for r in visible)
    ccr_clear = sum((r.get('adjusted_fixed_minus_wrong_lo') is not None and
                     (r['adjusted_fixed_minus_wrong_lo'] > 0 or r['adjusted_fixed_minus_wrong_hi'] < 0)) for r in visible)
    positive = sum(r.get('adjusted_fixed_minus_wrong_lo') is not None and r['adjusted_fixed_minus_wrong_lo'] > 0
                   for r in signed.values())
    lines.extend([f'共同切片的 8 个 CCR-mean 对照有 {est} 个达到拟合条件，其中 {ccr_clear} 个调整后区间排除零，'
                  f'另有 {positive} 个共同切片对照的有符号支持差调整区间完全为正。'
                  '切片按训练后的正误形成，回归系数作条件关联解释。', '',
                  '## 核验 3 · 全部切片与配对区间', '',
                  '覆盖率的分母为符合最终严格正误条件的题。Base+SFT 或 Base+GRPO 版本中，涉及第三方的差值'
                  '另以两端均有效的题为分母。Δ 栏第一行为 CCR-mean，第二行为长度（词元）。', ''])
    table(lines, ('配置', '切片 / 覆盖', 'N / 符合正误条件', 'CCR-mean Base/SFT/GRPO', 'L Base/SFT/GRPO',
                  'SFT−Base Δ [95% CI]', 'GRPO−Base Δ [95% CI]', 'SFT−GRPO Δ [95% CI]'), (
        (task_name((r['dataset'], r['model_size'])), f"{r['slice']} / {r['coverage_mode']}",
         f"{r['n']} / {r['status_eligible_n']}" + ('（N<5）' if r['n'] < MIN_N else ''),
         method_values(r, 'ccr_mean_avg'), method_values(r, 'length_avg', 1),
         *(effect(r, f'{pair}_ccr_mean') + '<br>' + effect(r, f'{pair}_length', 1)
           for pair in ('sft_minus_base', 'grpo_minus_base', 'sft_minus_grpo')))
        for r in summaries))
    changes = [r for r in summaries if r['slice'] in ('always_correct', 'jointly_fixed')]
    by_task = {(r['dataset'], r['model_size'], r['slice']): r for r in changes}
    flips = sum(np.sign(by_task[(*task, 'always_correct')][f'{m}_minus_base_ccr_mean']) !=
                np.sign(by_task[(*task, 'jointly_fixed')][f'{m}_minus_base_ccr_mean'])
                for task in EXPECTED for m in ('sft', 'grpo'))
    lines.extend([f'在始终正确与共同纠正两种切片间，8 个方法对照有 {flips} 个 CCR-mean 点估计变号。'
                  'CSV 同时列出有符号差、配对分母、逐题方向比例和单方法独修题的两种覆盖口径。', '',
                  '## 数据文件', '',
                  '- [逐题明细](p05_question_level_ccr_delta.csv)',
                  '- [错因子类](p05_subtype_breakdown.csv)',
                  '- [切片和配对区间](p05_slice_summary_ci.csv)',
                  '- [基座 CCR 与长度调整对照](p05_fixed_vs_still_wrong.csv)',
                  '- [原始曲线字段覆盖](p05_curve_field_audit.csv)', ''])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p0', type=Path, default=P0, help='Directory containing the existing P0 tables')
    parser.add_argument('--archive', type=Path, default=ARCHIVE, help='Parent of the frozen runs/ curve tree')
    parser.add_argument('--cache', type=Path, default=RUN, help='Directory containing measurement_questions.jsonl')
    parser.add_argument('--output', type=Path, help='New output directory, defaults to <p0>/p05')
    args = parser.parse_args()
    output = (args.output or args.p0 / 'p05').resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f'output already exists: {output}')
    sources, questions, transitions, common = p0_inputs(args.p0)
    frozen = measurements(args.cache)
    panels, counts, discrepancies = reconcile(questions, frozen, transitions, common)
    for record in counts:
        print(f"{task_name(record['task'])} / {record['cohort']}：{record['observed']} / {record['expected']}", flush=True)
    if discrepancies:
        heading = ['# P05 基线计数对账失败', '']
        table(heading, ('配置', '切片', '观察', '预期'),
              ((task_name(r['task']), r['cohort'], r['observed'], r['expected']) for r in counts))
        heading.extend(f'- {item}' for item in discrepancies)
        (output / REPORT).write_text('\n'.join(heading) + '\n', encoding='utf-8')
        raise SystemExit(f'Baseline reconciliation failed. See {output / REPORT}.')
    print('基线通过，开始审计原始曲线字段和梯形积分。', flush=True)
    try:
        curves, audit = audit_archive(args.archive.resolve(), sources, questions, frozen)
    except ValueError as error:
        (output / REPORT).write_text(f'# P05 原始曲线对账失败\n\n{error}\n', encoding='utf-8')
        raise
    with threadpool_limits(limits=1):
        detail, subtypes, summaries, contrasts = analyze(panels, questions, curves, common)
    outputs = dict(question_level_ccr_delta=detail, subtype_breakdown=subtypes, slice_summary_ci=summaries,
                   fixed_vs_still_wrong=contrasts, curve_field_audit=audit)
    for name, rows in outputs.items():
        write_csv(output / f'p05_{name}.csv', rows)
    write_report(output / REPORT, counts, audit, subtypes, summaries, contrasts)
    required(all((output / f'p05_{name}.csv').stat().st_size > 0 for name in outputs) and
             (output / REPORT).stat().st_size > 0, 'Empty P05 output')
    print(f"完成：{len(detail):,} 道配置题、{len(subtypes)} 行子类、{len(summaries)} 行切片，"
          f"有效曲线 {sum(r.get('curves', 0) for r in audit):,} 条，"
          f"有符号差 {sum(r.get('signed_curves', 0) for r in audit):,} 条。\n{output / REPORT}", flush=True)


if __name__ == '__main__':
    main()

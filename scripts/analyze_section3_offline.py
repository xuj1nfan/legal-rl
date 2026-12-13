"""Export the Section 3 closeout tables from the existing CPU-readable caches."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import kendalltau, rankdata

from scripts.section3_offline_data import (
    ARCHIVE, ENDPOINTS, PUBLISHED, RUN, STAGES, csv_rows, describe, jsonl, key_fields, measurements,
    original_rollout, required, write_csv,
)

BOOTSTRAPS = 5000
SEED = 42
SLOTS = ('facts', 'rule', 'exception')
DECOMP = ('Acc_0', 'Acc_final', 'p_01', 'p_10', 'D_k')
FROZEN_CEQ = {
    'ceq_rescored.csv': 'c30f748f0b9708629a2f06219c8c3babf12d3e0e01226e53e2e2c359031bb536',
    'ceq_paired_partial.csv': 'a4003bcb54d6275ae15837a196ef43d31a249b5ac4a0a5f828acc89f84f019dc',
}


def bootstrap(cohorts, columns):
    """Take the same draw of original cases for every endpoint in a task/size."""
    first = next(iter(cohorts.values()))
    order = sorted(first)
    case_ids = [first[q]['case_id'] for q in order]
    required(all(case_ids), 'Paired bootstrap needs a case ID on each question')
    cases = {c: i for i, c in enumerate(sorted(set(case_ids)))}
    groups = np.array([cases[c] for c in case_ids])
    n_cases = len(cases)
    required(n_cases > 1, 'Paired bootstrap needs at least two cases')
    size = np.bincount(groups, minlength=n_cases)
    weights = np.random.default_rng(SEED).multinomial(n_cases, np.full(n_cases, 1 / n_cases), size=BOOTSTRAPS)
    sizes = weights @ size
    estimates, samples = {}, {}
    for key, records in cohorts.items():
        required(records.keys() == first.keys() and [records[q]['case_id'] for q in order] == case_ids,
                 f'{key}: paired cohort identity or case grouping changed')
        values = np.asarray([columns(records[q]) for q in order])
        totals = np.zeros((n_cases, values.shape[1]), dtype=np.int64)
        np.add.at(totals, groups, values)
        estimates[key] = values.mean(axis=0)
        samples[key] = (weights @ totals) / sizes[:, None]
    return estimates, samples, n_cases


def decomposition(groups):
    def indicators(row):
        early, final = row['early_correct'], row['final_correct']
        required(early in (0, 1) and final in (0, 1), 'Early and final labels must cover all 800 questions')
        return early, final, (not early) and final, early and (not final), final - early

    def attach(out, name, estimate, sampling):
        low, high = np.quantile(sampling, (.025, .975), method='linear')
        out.update({name: float(estimate), f'{name}_ci_low': float(low), f'{name}_ci_high': float(high)})

    outputs = []
    for task in dict.fromkeys(key[:2] for key in ENDPOINTS):
        cohorts = {k: groups[k] for k in ENDPOINTS if k[:2] == task}
        base = task + ('base', 0)
        estimates, samples, n_cases = bootstrap(cohorts, indicators)
        for key in cohorts:
            values = estimates[key]
            required(np.isclose(values[4], values[2] - values[3]) and np.isclose(values[1], values[0] + values[4]),
                     f'{key}: early/final decomposition does not balance')
            out = dict(**key_fields(key), n=len(cohorts[key]), n_cases=n_cases, bootstrap_reps=BOOTSTRAPS,
                       correct_to_wrong_n=round(values[3] * len(cohorts[key])),
                       wrong_to_correct_n=round(values[2] * len(cohorts[key])))
            for i, metric in enumerate(DECOMP):
                attach(out, metric, values[i], samples[key][:, i])
            for i in (0, 1, 4):
                attach(out, f'delta_{DECOMP[i]}', values[i] - estimates[base][i], samples[key][:, i] - samples[base][:, i])
            required(np.isclose(out['delta_Acc_final'], out['delta_Acc_0'] + out['delta_D_k']),
                     f'{key}: change relative to base does not balance')
            outputs.append(out)
    return outputs


def main_metrics(groups):
    for key in STAGES:
        rows = list(groups[key].values())
        n = len(rows)
        gold = Counter(row['answer'] for row in rows)
        predicted = Counter(row['prediction'] for row in rows)
        correct = Counter(row['answer'] for row in rows if row['prediction'] == row['answer'])
        f1 = mean(2 * correct[y] / (gold[y] + predicted[y]) for y in gold)
        eci = [r['ECI'] for r in rows if r['ECI'] is not None]
        early = [r['early_correct'] for r in rows if r['early_correct'] is not None]
        lengths = [r['reasoning_tokens'] for r in rows if r['reasoning_tokens'] and r['reasoning_tokens'] > 0]
        ccr = [r for r in rows if r['CCR_AUC'] is not None]
        required(all(r['CCR_mean'] is not None and r['reasoning_tokens'] > 0 for r in ccr),
                 f'{key}: valid CCR requires a mean and positive reasoning length')
        slot_n = sum(r['slot_detail'] is not None and r['slot_detail']['endpoints'] is not None for r in rows)
        yield dict(**key_fields(key), test_n=n, strict_accuracy=mean(r['final_correct'] for r in rows),
                   strict_accuracy_n=n, macro_f1=f1, macro_f1_n=n,
                   early_accuracy=mean(early), early_n=len(early), early_coverage=len(early)/n,
                   eci_rate=mean(eci) if eci else None, eci_n=len(eci), eci_coverage=len(eci)/n,
                   ccr_n=len(ccr), ccr_coverage=len(ccr)/n, slot_n=slot_n, slot_coverage=slot_n/n,
                   reasoning_tokens_coverage=len(lengths)/n,
                   **describe([r['CCR_AUC'] for r in ccr], 'ccr_auc'),
                   **describe([r['CCR_mean'] for r in ccr], 'ccr_mean'),
                   **describe(lengths, 'reasoning_tokens'),
                   **describe([r['reasoning_tokens'] for r in ccr], 'ccr_valid_reasoning_tokens'))


def delta(full, blocked):
    return math.log(full) - math.log(blocked) if full > 0 and blocked > 0 else None


def direction(values, name):
    valid = [v for v in values if v is not None]
    return {**describe(valid, name),
            f'{name}_positive_n': sum(v > 0 for v in valid),
            f'{name}_zero_n': sum(v == 0 for v in valid),
            f'{name}_negative_n': sum(v < 0 for v in valid)}


def slot_results(groups):
    for key in STAGES:
        all_rows = list(groups[key].values())
        completed = []
        for r in all_rows:
            slot = r['slot_detail']
            if slot is None or slot['endpoints'] is None:
                continue
            required(r['CCR_AUC'] is not None and math.isclose(sum(slot['area']), r['CCR_AUC'], abs_tol=1e-9),
                     f'{key}: slot areas do not add to the original AUC')
            endpoints = slot['endpoints']
            required(len(endpoints) == 4 and [p['t'] for p in endpoints] == slot['bounds'],
                     f'{key}: exact boundary records do not match measured token offsets')
            completed.append(slot)
        n = len(completed)
        for i, name in enumerate(SLOTS):
            start, end = ([s['endpoints'][j] for s in completed] for j in (i, i+1))
            within = [b['full_gold'] - a['full_gold'] for a, b in zip(start, end)]
            yield dict(**key_fields(key), slot=name, slot_index=i+1, test_n=len(all_rows),
                       slot_valid_n=n, slot_coverage=n/len(all_rows),
                       **describe([s['area'][i] for s in completed], 'area_nat_token'),
                       **describe([s['bounds'][i+1]-s['bounds'][i] for s in completed], 'width_tokens'),
                       **describe([p['full_gold'] for p in start], 'full_gold_start'),
                       **describe([p['full_gold'] for p in end], 'full_gold_end'),
                       **describe([p['blocked_gold'] for p in start], 'blocked_gold_start'),
                       **describe([p['blocked_gold'] for p in end], 'blocked_gold_end'),
                       **direction([delta(p['full_gold'], p['blocked_gold']) for p in start], 'gold_delta_start'),
                       **direction([delta(p['full_gold'], p['blocked_gold']) for p in end], 'gold_delta_end'),
                       **direction(within, 'full_gold_change'))


def correlation(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return dict(pearson=None, spearman=None, kendall_tau_b=None, top_decile_overlap=None,
                    top_decile_a_n=None, top_decile_b_n=None)
    r_a, r_b = rankdata(a), rankdata(b)
    boundary = max(1, math.ceil(n / 10))
    a_top = a >= np.partition(a, n - boundary)[n - boundary]
    b_top = b >= np.partition(b, n - boundary)[n - boundary]
    return dict(pearson=float(np.corrcoef(a, b)[0, 1]), spearman=float(np.corrcoef(r_a, r_b)[0, 1]),
                kendall_tau_b=float(kendalltau(a, b, variant='b').statistic),
                top_decile_overlap=int(np.count_nonzero(a_top & b_top)),
                top_decile_a_n=int(np.count_nonzero(a_top)), top_decile_b_n=int(np.count_nonzero(b_top)))


def archived_curves(archive, measurement):
    gold_rows, comparison, ranks = [], [], []
    for key in STAGES:
        records = measurement[key]
        nearest = defaultdict(list)
        metrics = []
        seen = set()
        for r in jsonl(original_rollout(archive, key)):
            q = r['question_id']
            required(q in records and q not in seen, f'{key}: different frozen rollout cohort')
            seen.add(q)
            m = records[q]
            required(r['answer'] == m['answer'] and r['case_id'] == m['case_id'],
                     f'{key}: archived curve identity changed')
            if m['CCR_AUC'] is None:
                continue
            curve = r['CCR_curve']
            length = m['reasoning_tokens']
            required(curve[-1]['t'] == length and curve[0]['t'] == 0 and length > 0,
                     f'{key}: saved curve lacks its literal endpoints')
            gold = r['labels'].index(r['answer'])
            metrics.append((curve[-1]['d'], m['CCR_AUC'], m['CCR_mean']))
            selected = {}
            for point in curve:
                fraction = point['t'] / length
                bucket = min(10, int(fraction * 10 + .5))
                distance = abs(fraction - bucket / 10)
                if bucket not in selected or distance < selected[bucket][0]:
                    selected[bucket] = distance, fraction, point
            for bucket, (_, fraction, point) in selected.items():
                nearest[bucket].append((point['t'], fraction, point['d'],
                                        point['p_full'][gold], point['p_blocked'][gold]))
        required(seen == records.keys() and len(metrics) == sum(r['CCR_AUC'] is not None for r in records.values()),
                 f'{key}: incomplete endpoint sample')
        for bucket, rows in sorted(nearest.items()):
            tokens, fraction, kl, full, blocked = zip(*rows)
            gold_rows.append(dict(**key_fields(key), progress_bucket=bucket/10, test_n=len(records),
                                  valid_curve_n=len(metrics), bucket_n=len(rows), mean_token=mean(tokens),
                                  mean_actual_fraction=mean(fraction), mean_kl=mean(kl),
                                  mean_full_gold=mean(full), mean_blocked_gold=mean(blocked),
                                  **direction([delta(a,b) for a,b in zip(full,blocked)], 'gold_delta')))
        last, auc, strength = zip(*metrics)
        ranks.append(dict(**key_fields(key), valid_n=len(metrics), endpoint_kl_mean=mean(last),
                          ccr_auc_mean=mean(auc), ccr_mean_mean=mean(strength)))
        for measure, values in [('ccr_auc', auc), ('ccr_mean', strength)]:
            comparison.append(dict(**key_fields(key), comparison=measure, test_n=len(records), valid_n=len(last),
                                   **describe(last, 'endpoint_kl'), **correlation(last, values)))
    for task in dict.fromkeys(k[:2] for k in STAGES):
        selected = [r for r in ranks if (r['dataset'],r['model_size']) == task]
        for name in ('endpoint_kl', 'ccr_auc', 'ccr_mean'):
            order = rankdata([-r[f'{name}_mean'] for r in selected])
            for r, rank in zip(selected, order):
                r[f'{name}_rank_within_task_scale'] = float(rank)
    return gold_rows, comparison, ranks


def number(value):
    return None if value == 'NA' else float(value)


def final_ceq(run, tables):
    for name, digest in FROZEN_CEQ.items():
        required(hashlib.sha256((tables/name).read_bytes()).hexdigest() == digest,
                 f'{name}: existing C/E/Q snapshot differs from the frozen result')
    manifest = json.loads((run/'manifest.json').read_text())
    legacy = run / manifest['ceq_output'] / 'readouts/legacy'
    cache = defaultdict(dict)
    for f in sorted(legacy.rglob('*.json')):
        d, s, m, k = f.relative_to(legacy).parts[:4]
        r = json.loads(f.read_text())
        key = d, s, m, int(k)
        required(r['valid'] and r['question_id'] not in cache[key], 'Invalid or repeated frozen C/E/Q readout')
        cache[key][r['question_id']] = r
    required(sum(len(v) for v in cache.values()) == 1029, 'Expected exactly 1,029 frozen C/E/Q readouts')
    snapshot = csv_rows(tables/'ceq_rescored.csv')
    final = []
    for r in snapshot:
        key = r['dataset'], r['model_size'], r['method'], int(r['milestone'])
        group = cache[key].values()
        s1 = sum(x['correct'] for x in group)
        n = len(group)
        required((n, s1, n-s1) == (int(r['valid']),int(r['s1']),int(r['s0'])),
                 f'{key}: C/E/Q cached membership disagrees with published aggregates')
        for polarity, column in ((True,'mean_u'),(False,'mean_v')):
            signed = [x['signed'] for x in group if x['correct'] is polarity]
            old_value = number(r[column])
            required((not signed and old_value is None) or
                     (bool(signed) and old_value is not None and math.isclose(mean(signed), old_value, abs_tol=1e-12)),
                     f'{key}: signed C/E/Q values disagree with the frozen result')
        previous = int(r['previous_valid_arms'])
        final.append(dict(**r, coverage_of_previous_valid_arms=n/previous if previous else None))
    old_pairs = csv_rows(tables/'ceq_paired_partial.csv')
    pairs = []
    for r in old_pairs:
        n, attempted = int(r['valid_question_pairs']), int(r['attempted_questions'])
        pairs.append(dict(**r, s1=n if r['group']=='S1' else 0, s0=n if r['group']=='S0' else 0,
                          coverage=n/attempted if attempted else None))
        required(n or all(r[k]=='NA' for k in ('base_bounded','final_bounded','q_net_difference')),
                 'Frozen empty C/E/Q pair cell must remain NA')
    required(len(final)==40 and len(pairs)==24 and sum(r['s1'] for r in pairs)==30
             and sum(r['s0'] for r in pairs)==3, 'Unexpected C/E/Q snapshot coverage')
    return final, pairs


def report(path, main, split, slots, endpoints, rescored, paired):
    def percent(v):
        return f'{100*v:.2f}%'

    def pp(v, lo=None, hi=None):
        if lo is None:
            return f'{100*v:+.2f}'
        return f'{100*v:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]'

    eligible = sum(r['slot_valid_n'] for r in slots if r['slot_index'] == 1)
    valid = sum(r['ccr_n'] for r in main)
    lines = [
        '# 第 3 节离线统计收口',
        '',
        '统计使用固定的 40 组锁定测试记录、既有过程曲线和已核验的行为缓存。'
        '本次收口保持已发表的 1,029 条局部编辑重打分和 33 个同题配对固定。',
        '',
        '## 3.6.2 常规测试题的早期与后续改善',
        '',
        '各行分母为 800，早期答案为固定候选顺序下的最高分标签，最终答案使用冻结的严格解析。'
        '早期到最终净变化满足 $D_k=p_{01}-p_{10}$，终点相对基座满足 '
        r'$\Delta\mathrm{Acc}_{\rm final}=\Delta\mathrm{Acc}_0+\Delta D_k$。'
        '区间按原始案件配对重抽 5,000 次，表内变化量和区间以百分点计。',
        '',
        '| 任务 | 规模 | 方法 | 早期准确率 | 严格最终准确率 | 错→对 | 对→错 | Δ早期准确率 [95% CI] | Δ净变化 [95% CI] |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for r in split:
        lines.append(f'| {r["dataset"]} | {r["model_size"]} | {r["method"]} | {percent(r["Acc_0"])} | '
                     f'{percent(r["Acc_final"])} | {percent(r["p_01"])} | {percent(r["p_10"])} | '
                     f'{pp(r["delta_Acc_0"], r["delta_Acc_0_ci_low"], r["delta_Acc_0_ci_high"])} | '
                     f'{pp(r["delta_D_k"], r["delta_D_k_ci_low"], r["delta_D_k_ci_high"])} |')
    lines.extend([
        '', '## 3.6.3 主表与 3.3.3 槽位方向', '',
        f'主表覆盖 {len(main)} 组、{sum(r["test_n"] for r in main):,} 条记录。有效 CCR 为 {valid:,} 条，'
        f'槽位边界与三槽位面积共同有效 {eligible:,} 条。主表分别列出严格准确率、Macro-F1、ECI、'
        'CCR-AUC、CCR-mean、长度和有效分母。IQR 列为 Q3 减 Q1，Q1 与 Q3 也单列。',
        '',
        '槽位面积来自原始 KL 曲线按 Token 偏移分段线性积分。槽位表提供实测边界的 '
        r'$\delta_t(y^*)=\log P^F_t(y^*)-\log P^B_t(y^*)$'
        ' 和槽内正常读出对金标概率的变化，正、零、负的记录数分别报告。'
        '任一分支概率为零时，对数差的有效分母相应扣除。过程图数据把实测节点按相对进度就近归入 0.0 至 1.0 的十分位，'
        '同题同桶保留最近节点，等距时取先出现的节点。',
        '', '## 终点 KL 对照', '',
        f'终点对照覆盖 {len(endpoints)} 个组内指标比较。终点取同一固定候选支持集上原曲线的实际 '
        '$d(L)$。Pearson、Spearman、Kendall tau-b 和前十分位重叠以同一组有效题计算。'
        '前十分位纳入边界并列，表中同时给出两侧实际集合大小。组均值排名在各任务与规模的 10 个检查点内按降序计算，并列取平均名次。',
        '', '## C/E/Q 最终归档', '',
        f'重打分表覆盖 {len(rescored)} 组，共 {sum(int(r["valid"]) for r in rescored):,} 条有效记录。'
        f'同题表保留 {len(paired)} 个方法与条件组，共 {sum(r["s1"]+r["s0"] for r in paired)} 个有效配对'
        f'（S1 为 {sum(r["s1"] for r in paired)}、S0 为 {sum(r["s0"] for r in paired)}）。'
        '重打分表的覆盖率同时提供原提交和原三臂有效作分母。同题表以尝试题数为分母。'
        '空条件组的指标和零分母比例记为 NA。跨检查点同题样本作为已核验的阶段结果归档。',
        '', '## 数据表', '',
        '- [常规测试题准确率分解与配对区间](tables/section3_accuracy_decomposition.csv)',
        '- [完整主表](tables/section3_main_metrics.csv)',
        '- [槽位面积与边界方向](tables/section3_slot_direction.csv) · [实测进度曲线](tables/section3_gold_curve.csv)',
        '- [终点 KL 相关性](tables/section3_endpoint_ccr_comparison.csv) · [检查点排序](tables/section3_endpoint_ccr_ranks.csv)',
        '- [最终 C/E/Q 重打分汇总](tables/section3_ceq_final_rescored.csv) · [最终同题阶段汇总](tables/section3_ceq_final_paired.csv)',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, default=RUN)
    cli.add_argument('--archive', type=Path, default=ARCHIVE)
    cli.add_argument('--output', type=Path, default=PUBLISHED)
    args = cli.parse_args()
    groups = measurements(args.run)
    split = decomposition(groups)
    main = list(main_metrics(groups))
    slots = list(slot_results(groups))
    curves, endpoints, ranks = archived_curves(args.archive, groups)
    rescored, paired = final_ceq(args.run, PUBLISHED / 'tables')
    required(sum(r['slot_valid_n'] for r in slots if r['slot_index']==1)==29403, 'Changed slot-boundary coverage')
    output = args.output / 'tables'
    for name, rows in [('accuracy_decomposition', split), ('main_metrics', main), ('slot_direction', slots),
                       ('gold_curve', curves), ('endpoint_ccr_comparison', endpoints), ('endpoint_ccr_ranks', ranks),
                       ('ceq_final_rescored', rescored), ('ceq_final_paired', paired)]:
        write_csv(output/f'section3_{name}.csv', rows)
    report(args.output/'FINAL_OFFLINE_RESULTS.md', main, split, slots, endpoints, rescored, paired)


if __name__ == '__main__':
    main()

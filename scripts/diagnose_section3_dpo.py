"""Summarize DPO output failures from saved text, recorded labels and token IDs."""

import argparse
import hashlib
import re
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

from legal_rl.structure import ALIASES, ANY_SLOT, MARKERS, SLOTS
from scripts.section3_offline_data import (
    ARCHIVE, DPO, PUBLISHED, ROOT, RUN, csv_rows, describe, jsonl, key_fields, measurements,
    original_rollout, required, write_csv,
)

LEX4 = ('lexeval', '4b', 'dpo', 100)
LEX9 = ('lexeval', '9b', 'dpo', 100)
SLJA9 = ('slja', '9b', 'dpo', 100)
SLOT_ORDER = (*SLOTS, 'final')
STATE = re.compile(r'^\s*(yes|no|unknown)\s*[:：]', re.I)
RECOVERY = re.compile(r'^([A-D])(?:$|[\s.．、:：)）])')
REPEAT_SPAN = 16


def percent(value):
    return f'{(Decimal(str(value)) * 100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)}%'


def repeats(tokens):
    previous = {}
    for i in range(len(tokens) - REPEAT_SPAN + 1):
        span = tuple(tokens[i:i + REPEAT_SPAN])
        first = previous.setdefault(span, i)
        if i - first >= REPEAT_SPAN:
            return True
    return False


def diagnose(raw, recovered):
    text = raw['completion']
    markers = list(ANY_SLOT.finditer(text))
    order = [ALIASES[m.group(1).lower()] for m in markers]
    counts = Counter(order)
    final = next((m for m, slot in zip(markers, order) if slot == 'final'), None)
    conclusion = text[final.end():].strip() if final else ''
    first_line = conclusion.splitlines()[0].strip() if conclusion else ''
    parsed = first_line if first_line in raw['labels'] else None
    required(parsed == raw['prediction'], 'Strict-parser reconstruction disagrees with frozen prediction')
    if parsed is not None:
        parse = 'legal_label'
    elif final is None:
        parse = 'missing_final_marker'
    elif not first_line:
        parse = 'empty_conclusion'
    elif recovered is not None:
        parse = 'recoverable_leading_option'
    else:
        parse = 'other_non_candidate_conclusion_line'
    missing = [name for name in SLOT_ORDER if not counts[name]]
    duplicate = [name for name in SLOT_ORDER if counts[name] > 1]
    unique_order = list(dict.fromkeys(order))
    reordered = unique_order != sorted(unique_order, key=SLOT_ORDER.index)
    states = {}
    for i, (marker, slot) in enumerate(zip(markers, order)):
        if slot != 'final':
            end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
            state = STATE.match(text[marker.end():end])
            states.setdefault(slot, []).append(state[1].lower() if state else None)
    bad_state = any(state is None for found in states.values() for state in found)
    if duplicate:
        template = 'repeated_marker'
    elif missing:
        template = 'missing_marker'
    elif reordered:
        template = 'markers_out_of_order'
    elif bad_state:
        template = 'malformed_reasoning_state'
    elif not first_line:
        template = 'empty_conclusion'
    else:
        template = 'valid_template'
    required((template == 'valid_template') == raw['structure_valid'],
             'Template reconstruction disagrees with frozen structural flag')
    tokens = raw['generated_token_ids']
    marks = [f'[{MARKERS[name]}]' for name in order]
    flags = dict(template_broken=not raw['structure_valid'], missing_final_marker=final is None,
                 missing_reasoning_marker=any(name in missing for name in SLOTS),
                 repeated_marker=bool(duplicate), reordered_markers=reordered, malformed_state=bad_state,
                 reached_token_limit=len(tokens) >= raw['rollout_max_new_tokens'], repeated_token_span=repeats(tokens))
    return parse, template, flags, marks, (RECOVERY.match(first_line) if first_line else None)


def recovered_labels():
    path = ROOT / 'qwen35_dpo_experiment_summary/details/lexeval_recovered_answers.csv.gz'
    found = {}
    for r in csv_rows(path):
        if r['method'] == 'dpo':
            key = ('lexeval', r['model'].lower().split('-')[-1], 'dpo', int(r['milestone']))
            identity = key, r['question_id']
            required(identity not in found, 'Duplicate archived LexEval recovered label')
            found[identity] = r['recovered_prediction'], r['answer']
    return found


def analyze(archived, measures, key, recovered):
    results = []
    questions = set()
    for number, raw in enumerate(jsonl(original_rollout(archived, key)), 1):
        q = raw['question_id']
        required(q not in questions and q in measures, f'{key}: wrong question in frozen rollout')
        questions.add(q)
        m = measures[q]
        required(all(raw[k] == m[k] for k in ('answer', 'prediction', 'case_id')),
                 f'{key}: rollout identity disagrees with frozen metrics')
        record = recovered.get((key, q))
        if record:
            required(record[1] == raw['answer'] and raw['prediction'] is None,
                     f'{key}: inconsistent archived recovery label')
        label = record[0] if record else None
        parse, template, flags, markers, prefix = diagnose(raw, label)
        if label is not None:
            required(prefix is not None and prefix[1] == label,
                     f'{key}: recovery prefix disagrees with archived label')
        length = m['reasoning_tokens']
        results.append(dict(q=q, archive_line=number, answer=raw['answer'], parsed=raw['prediction'],
                            recovered_option=label, restored_correct=int((raw['prediction'] or label) == raw['answer']),
                            strict_correct=m['final_correct'], early_correct=m['early_correct'],
                            has_ccr=m['CCR_AUC'] is not None, has_slot=m['slot_detail'] is not None
                            and m['slot_detail']['endpoints'] is not None, reasoning_tokens=length if length else None,
                            generated_tokens=len(raw['generated_token_ids']), parse=parse, template=template,
                            flags=flags, markers=markers, markers_total=len(markers), leading_option=prefix[1] if prefix else None))
    required(questions == measures.keys(), f'{key}: question set mismatch')
    return results


def group_stats(records):
    n = len(records)
    return dict(test_n=n, strict_correct_n=sum(r['strict_correct'] for r in records),
                strict_accuracy=mean(r['strict_correct'] for r in records),
                restored_correct_n=sum(r['restored_correct'] for r in records),
                restored_accuracy=mean(r['restored_correct'] for r in records),
                recovered_predictions_n=sum(r['recovered_option'] is not None for r in records),
                valid_ccr_n=sum(r['has_ccr'] for r in records), valid_slot_n=sum(r['has_slot'] for r in records),
                valid_ccr_rate=mean(r['has_ccr'] for r in records), valid_slot_rate=mean(r['has_slot'] for r in records),
                **describe([r['reasoning_tokens'] for r in records], 'reasoning_tokens'),
                **describe([r['reasoning_tokens'] for r in records if r['has_ccr']], 'valid_ccr_reasoning_tokens'),
                **describe([r['generated_tokens'] for r in records], 'generated_tokens'))


def failure_rows(key, records):
    for axis, codes in (
        ('strict_label', ('legal_label', 'missing_final_marker', 'empty_conclusion',
                          'recoverable_leading_option', 'other_non_candidate_conclusion_line')),
        ('template', ('valid_template', 'repeated_marker', 'missing_marker', 'markers_out_of_order',
                      'malformed_reasoning_state', 'empty_conclusion')),
        ('overlapping_flags', tuple(records[0]['flags'])),
    ):
        field = {'strict_label': 'parse', 'template': 'template'}.get(axis)
        for code in codes:
            subset = [r for r in records if (r[field] == code if field else r['flags'][code])]
            yield dict(**key_fields(key), axis=axis, error=code, n=len(subset),
                       denominator=len(records), rate=len(subset) / len(records),
                       strictly_unparsed_n=sum(r['parsed'] is None for r in subset),
                       budget_hit_n=sum(r['flags']['reached_token_limit'] for r in subset),
                       repeated_span_n=sum(r['flags']['repeated_token_span'] for r in subset))


def survivors(records):
    groups = []
    for value, group in ((True, 'valid_ccr'), (False, 'missing_ccr')):
        subset = [r for r in records if r['has_ccr'] is value]
        n = len(subset)
        required(all(r['early_correct'] is not None for r in subset), 'Early predictions missing from DPO cohort')
        groups.append(dict(group=group, early_n=n, early_correct_n=sum(r['early_correct'] for r in subset),
                           early_accuracy=mean(r['early_correct'] for r in subset),
                           token_limit_n=sum(r['flags']['reached_token_limit'] for r in subset),
                           token_limit_rate=mean(r['flags']['reached_token_limit'] for r in subset), **group_stats(subset)))
    groups.append(dict(group='valid_minus_missing', **{
        name: groups[0][name] - groups[1][name] for name in (
            'early_accuracy', 'strict_accuracy', 'restored_accuracy', 'generated_tokens_mean',
            'generated_tokens_median', 'token_limit_rate')}))
    return groups


def examples(stage_records):
    choices = (
        (LEX4, '可恢复的句首选项', lambda r: r['parse'] == 'recoverable_leading_option'
         and r['restored_correct'] and not r['flags']['reached_token_limit']),
        (LEX4, '无结论标记且触顶', lambda r: r['parse'] == 'missing_final_marker'
         and r['flags']['reached_token_limit']),
        (LEX4, '有结论标记但无可恢复选项', lambda r: r['parse'] == 'other_non_candidate_conclusion_line'
         and not r['flags']['reached_token_limit']),
        (SLJA9, '答案可解析但槽位复读', lambda r: r['has_ccr'] and r['flags']['repeated_marker']
         and r['flags']['repeated_token_span'] and r['flags']['reached_token_limit']),
        (LEX9, '结论标记后空白', lambda r: r['parse'] == 'empty_conclusion'),
    )
    for i, (key, title, predicate) in enumerate(choices, 1):
        r = min((r for r in stage_records[key] if predicate(r)),
                key=lambda r: hashlib.sha256(r['q'].encode()).hexdigest())
        marks = r['markers']
        if len(marks) > 10:
            marks = marks[:8] + ['…'] + marks[-2:]
        # Publish a structural excerpt, with the exact local row available for inspection.
        if r['parsed'] is not None:
            final = r['parsed']
        elif r['recovered_option']:
            final = r['recovered_option'] + '〈后接分隔符或解释〉'
        else:
            final = {'missing_final_marker': '〈无可识别结论标记〉', 'empty_conclusion': '〈空〉'}.get(
                r['parse'], '〈首行不是可恢复的候选选项〉')
        yield dict(example=i, **key_fields(key), label=title, archive_line=r['archive_line'],
                   markers=' '.join(marks) or '〈无匹配槽位标记〉', markers_total=r['markers_total'],
                   final_line_shape=final, gold=r['answer'], generated_tokens=r['generated_tokens'],
                   template=r['template'], repeated_span=r['flags']['repeated_token_span'],
                   has_ccr=r['has_ccr'], has_slot=r['has_slot'])


def report(path, dual, failure, survivor, case_rows):
    terminal = {tuple(r[k] for k in ('dataset', 'model_size')): r for r in dual if r['milestone'] == 100}
    focus = terminal['lexeval', '4b']
    available, missing, _ = survivor
    lines = [
        '# DPO 解析异常与 CCR 覆盖诊断', '',
        '数据来自正式 DPO 锁定测试集的冻结输出。表中只使用已记录的标签、输出 Token 和机制指标。',
        '', '## 双口径对照（100% 检查点）', '',
        'LexEval 恢复口径复用原归档中的逐题恢复选项。SLJA 使用唯一罪名严格匹配，两个口径数值相同。'
        '推理长度统计覆盖记录有正长度的轨迹，CCR 有效子集的长度统计另外列在 CSV。',
        '', '| 任务 | 规模 | 严格准确率 | 恢复准确率 | CCR 有效数 | 槽位有效数 | 推理长度中位数 [Q1, Q3] |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for d, s in [('lexeval', '4b'), ('lexeval', '9b'), ('slja', '4b'), ('slja', '9b')]:
        r = terminal[d, s]
        lines.append(f'| {d} | {s.upper()} | {percent(r["strict_accuracy"])} | {percent(r["restored_accuracy"])} | '
                     f'{r["valid_ccr_n"]}/800 | {r["valid_slot_n"]}/800 | '
                     f'{r["reasoning_tokens_median"]:g} [{r["reasoning_tokens_q1"]:g}, {r["reasoning_tokens_q3"]:g}] |')
    lines.extend([
        '', '## 失败类型与复读判据', '',
        '严格标签和模板错误分别使用互斥分类。模板分类按标记重复、标记缺失、次序错乱、状态栏非法和空结论的顺序归类。'
        '重叠标志单列，可同时记录在一条轨迹上。达到生成上限指已保存 Token 数达到原运行预算。'
        '复读标志指同一连续 16 Token 序列在同一输出中出现于两个不重叠的位置。',
        '', '| 任务 | 规模 | 严格标签失败 | 缺结论标记 | 空结论 | 可恢复的句首选项 | 其他非法结论首行 | 模板破坏 | 达预算上限 | 复读标志 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for d, s in [('lexeval', '4b'), ('lexeval', '9b'), ('slja', '4b'), ('slja', '9b')]:
        rows = {(r['axis'], r['error']): r['n'] for r in failure
                if (r['dataset'], r['model_size'], r['milestone']) == (d, s, 100)}
        cols = [800-rows['strict_label', 'legal_label'], *(rows['strict_label', k] for k in (
            'missing_final_marker', 'empty_conclusion', 'recoverable_leading_option',
            'other_non_candidate_conclusion_line')), *(rows['overlapping_flags', k] for k in (
            'template_broken', 'reached_token_limit', 'repeated_token_span'))]
        lines.append(f'| {d} | {s.upper()} | ' + ' | '.join(map(str, cols)) + ' |')
    lines.extend([
        '', '## LexEval 4B 终点的 CCR 选择性缺失', '',
        '| 分组 | 题数 | 早期准确率 | 严格准确率 | 恢复准确率 | 生成 Token 均值 | 生成 Token 中位数 [Q1, Q3] |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for label, r in [('CCR 有效', available), ('CCR 缺失', missing)]:
        lines.append(f'| {label} | {r["test_n"]} | {r["early_accuracy"]:.2%} | {r["strict_accuracy"]:.2%} | '
                     f'{r["restored_accuracy"]:.2%} | {r["generated_tokens_mean"]:.2f} | '
                     f'{r["generated_tokens_median"]:g} [{r["generated_tokens_q1"]:g}, {r["generated_tokens_q3"]:g}] |')
    lines.extend([
        '',
        f'有效组和缺失组分别有 {available["token_limit_n"]} 和 {missing["token_limit_n"]} 题达到生成上限。'
        f'历史恢复规则从缺失组找回 {focus["recovered_predictions_n"]} 个候选选项，'
        f'其中 {missing["restored_correct_n"]} 个正确。'
        '两组在输出长度及恢复后表现上有明显差异，CCR 缺失与结论解析规则相关。'
        '因此，159.794 是 339 道具有有效 CCR 题的子集均值。'
        '缺失组没有 CCR 观测，无法从现有缓存估计全体 800 题的 CCR 均值或推断偏差方向。',
        '', '## 五条典型失败案例', '',
        '以下展示实际输出的槽位标记与结论行结构。行号对应指定任务和规模的 DPO 100% 原始测试集 JSONL，从 1 开始。',
        '',
    ])
    for r in case_rows:
        lines.append(f'- **案例 {r["example"]}，{r["label"]}。** {r["dataset"]} {r["model_size"].upper()} '
                     f'原始行 {r["archive_line"]}，{r["generated_tokens"]} 个输出 Token。'
                     f'标记序列为 {r["markers"]}。结论行结构为 {r["final_line_shape"]}。')
    lines.extend([
        '', '## 数据表', '',
        '- [DPO 双口径与有效分母](tables/dpo_dual_protocol.csv)',
        '- [各检查点失败分布](tables/dpo_failure_types.csv)',
        '- [LexEval 4B 终点的 CCR 分组差异](tables/dpo_lexeval4b_ccr_selection.csv)',
        '- [五条典型失败结构](tables/dpo_failure_examples.csv)', '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--output', type=Path, default=PUBLISHED)
    args = parser.parse_args()
    measured = measurements(args.run)
    recovered = recovered_labels()
    records = {k: analyze(args.archive, measured[k], k, recovered) for k in DPO}
    dual = [dict(**key_fields(k), **group_stats(v)) for k, v in records.items()]
    exported_recovery = csv_rows(ROOT / 'qwen35_dpo_experiment_summary/tables/lexeval_answer_recovery.csv')
    expected = {(row['model'].lower().split('-')[-1], int(row['milestone'])): row
                for row in exported_recovery if row['method'] == 'dpo'}
    for r in dual:
        if r['dataset'] == 'lexeval':
            old = expected[r['model_size'], r['milestone']]
            required(int(old['final_correct_n']) == r['restored_correct_n']
                     and int(old['strict_correct_n']) == r['strict_correct_n'],
                     'Dual-protocol results disagree with previous recovery summary')
    cases = list(examples(records))
    failures = [row for k, v in records.items() for row in failure_rows(k, v)]
    selection = survivors(records[LEX4])
    required([r['test_n'] for r in selection[:2]] == [339, 461], 'Unexpected LexEval DPO 4B cohorts')
    tables = args.output / 'tables'
    for name, rows in (('dpo_dual_protocol', dual), ('dpo_failure_types', failures),
                       ('dpo_lexeval4b_ccr_selection', selection), ('dpo_failure_examples', cases)):
        write_csv(tables / f'{name}.csv', rows)
    report(args.output / 'DPO_DIAGNOSIS.md', dual, failures, selection, cases)


if __name__ == '__main__':
    main()

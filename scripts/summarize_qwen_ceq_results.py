"""Export the finished formal C/E/Q run into the three experiment summaries."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / 'runs/qwen-ceq/run-formal-a-trained'
METHODS = ('sft', 'dpo', 'grpo')
FIELDS = ('dataset', 'model_size', 'method', 'milestone', 'base_quadrant', 'n', 'valid', 'coverage',
          'C', 'C_n', 'E', 'E_n', 'Q', 'Q_n', 'Q_ctrl', 'Q_ctrl_n', 'Q_net', 'Q_net_n',
          'arm_status_counts', 'arm_valid_n', 'submitted_length_balance', 'paired_valid_length_balance',
          'task', 'checkpoint', 'protocol')


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        out = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        out.writeheader()
        for row in rows:
            out.writerow({k: json.dumps(row[k], ensure_ascii=False, sort_keys=True) if isinstance(row.get(k), (dict, list)) else row.get(k) for k in fields})


def fmt(value):
    return 'NA' if value is None else f'{value:.4f}'


def main():
    behavior = read_jsonl(RUN / 'behavior.summary.jsonl')
    correlations = read_jsonl(RUN / 'length_correlations.jsonl')
    interventions = read_jsonl(RUN / 'interventions.jsonl')
    if len(interventions) != 1397:
        raise ValueError('Expected 1,397 intervention records')
    key = lambda x: (x['dataset'], x['model_size'], x['milestone'], x.get('base_quadrant', ''))
    for method in METHODS:
        directory = ROOT / f'qwen35_{method}_experiment_summary'
        tables, details = directory / 'tables', directory / 'details'
        tables.mkdir(parents=True, exist_ok=True); details.mkdir(parents=True, exist_ok=True)
        summaries = sorted((r for r in behavior if r['method'] == method), key=key)
        all_rows = [r for r in summaries if r['base_quadrant'] == 'all']
        quadrant_rows = [r for r in summaries if r['base_quadrant'] != 'all']
        corr = [r for r in correlations if r['method'] == method and r['scope'] == 'checkpoint']
        records = [r for r in interventions if r['method'] == method]
        if len(all_rows) != 12 or sum(r['n'] for r in all_rows) != len(records):
            raise ValueError(f'{method}: group count or sample count mismatch')
        write_csv(tables / 'ceq_checkpoints.csv', all_rows, FIELDS)
        write_csv(tables / 'ceq_quadrants.csv', quadrant_rows, FIELDS)
        write_csv(tables / 'ceq_length_correlations.csv', corr, tuple(correlations[0]))
        with gzip.open(details / 'ceq_interventions.jsonl.gz', 'wt', encoding='utf-8', newline='\n') as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        n = len(records); valid = sum(r['valid'] for r in all_rows)
        digest = {name: hashlib.sha256((RUN / name).read_bytes()).hexdigest() for name in ('interventions.jsonl', 'behavior.summary.jsonl', 'length_correlations.jsonl')}
        lines = [f'# Qwen3.5 {method.upper()} C/E/Q 探测结果', '',
                 f'方案 A 正式运行完成：{n} 条提交样本，三臂共同有效 {valid} 条（{valid/n:.1%}），共 12 个检查点。原始总输出保存在实验机的 `runs/qwen-ceq/run-formal-a-trained/`，代码提交 `7eb5949e1b615bbc44709b227a8e674fb2b35f4a`。', '',
                 '模型为 Qwen3.5-4B／9B，数据集为 SLJA／LexEval，检查点为 25%／50%／100%。冻结原轨迹、案情和严格金标；状态翻转和措辞对照分别续写。三臂均需最终标签合法、结构有效且评分有限，才进入指标统计。温度 0、最大续写 512 Token、seed 42、tau=1，三臂前缀 Token 跨度不超过 3。', '',
                 'C 是原答正确样本在翻转后的金标对数似然下降响应，E 是原答错误样本的上升响应；Q 和 Q_ctrl 分别是翻转臂、措辞对照臂相对原始预测的变化比例，Q_net = Q − Q_ctrl。C_n、E_n 是各自分母；NA 表示没有符合条件的有效样本，不等于零。覆盖率是三臂有效数除以提交数。', '',
                 '| 数据集 | 模型 | 检查点 | 有效 / 提交 | 覆盖率 | C (n) | E (n) | Q | Q_ctrl | Q_net |',
                 '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in all_rows:
            lines.append(f"| {r['dataset'].upper()} | {r['model_size'].upper()} | {r['milestone']}% | {r['valid']} / {r['n']} | {r['coverage']:.1%} | {fmt(r['C'])} ({r['C_n']}) | {fmt(r['E'])} ({r['E_n']}) | {fmt(r['Q'])} | {fmt(r['Q_ctrl'])} | {fmt(r['Q_net'])} |")
        lines += ['', '表中数值四舍五入，完整精度见 CSV。小分母和低覆盖率会限制解释，不能把缺失值当作 0。']
        if method == 'dpo':
            lines += ['', 'SLJA 9B DPO 100% 无合格修复性样本，E 为 NA；该组仅 1/42 条三臂有效。LexEval 9B DPO 100% 为 0/3 条有效，所有指标均为 NA。']
        lines += ['', '## 文件与诊断', '',
                  '- [检查点汇总 CSV](tables/ceq_checkpoints.csv)：12 组主表，含各指标分母、三臂状态及 Token 长度统计。',
                  '- [基座象限分组 CSV](tables/ceq_quadrants.csv)：按检查点和基座象限拆分。',
                  '- [长度相关性 CSV](tables/ceq_length_correlations.csv)：各检查点、极性分组的 Pearson 和 Spearman 结果；常量或样本不足时为空并记录状态。跨检查点重复题号影响独立性，p 值仅作描述性诊断。原始跨方法合并结果保留在总输出中，未归入单一方法。',
                  '- [逐题结果 JSONL.gz](details/ceq_interventions.jsonl.gz)：包含原轨迹、三臂状态、续写、分数及样本 ID。',
                  '- [协议说明](../docs/qwen_ceq.md) · [生成脚本](../scripts/summarize_qwen_ceq_results.py)。', '', '## 原始结果 SHA-256', '']
        lines.extend(f'- `{name}`: `{value}`' for name,value in digest.items())
        (directory / 'CEQ.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        readme = directory / 'README.md'
        text = readme.read_text(encoding='utf-8')
        link = '[C/E/Q 正式探测结果](CEQ.md)'
        if link not in text:
            first, rest = text.split('\n', 1)
            readme.write_text(first + '\n\n' + link + '\n' + rest, encoding='utf-8')
        print(method, 'groups',len(all_rows),'samples',n,'valid',valid,'correlations',len(corr))


if __name__ == '__main__':
    main()

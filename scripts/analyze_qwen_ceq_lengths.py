"""Compute length sensitivity diagnostics from saved formal C/E/Q outcomes."""
import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path

from scipy.stats import pearsonr, spearmanr

from legal_rl.common import read_jsonl
from legal_rl.intervene import PAIRED_CEQ_PROTOCOL
from scripts.run_slja_qwen import atomic_write
from scripts.validate_qwen_ceq import STAGE_FIELDS, json_lines, stage_key


def correlation(x, y, statistic):
    if len(x) < 3:
        return None, None, 'insufficient_n'
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None, None, 'constant_input'
    result = statistic(x, y)
    if not isfinite(result.statistic) or not isfinite(result.pvalue):
        return None, None, 'undefined'
    return float(result.statistic), float(result.pvalue), 'ok'


def length_correlations(rows):
    cohorts = defaultdict(list)
    for row in rows:
        if row.get('protocol') != PAIRED_CEQ_PROTOCOL:
            raise ValueError('Length analysis requires formal Plan A results')
        stage = stage_key(row)
        for scope in (stage, (None,) * len(STAGE_FIELDS)):
            cohorts[(*scope, 'all')].append(row)
            cohorts[(*scope, row['polarity'])].append(row)
    for (*stage, polarity), cohort in cohorts.items():
        context = dict(zip(STAGE_FIELDS, stage))
        valid = [row for row in cohort if row['intervention_status'] == 'ok']
        delta_flip = [row['delta_flip'] for row in valid]
        delta_ctrl = [row['delta_ctrl'] for row in valid]
        comparisons = (
            ('delta_flip', delta_flip, 'sf_minus_s0', [row['sf'] - row['s0'] for row in valid]),
            ('delta_flip', delta_flip, 'Q', [row['Q'] for row in valid]),
            ('delta_ctrl', delta_ctrl, 'sctrl_minus_s0', [row['sctrl'] - row['s0'] for row in valid]),
            ('delta_ctrl', delta_ctrl, 'Q_ctrl', [row['Q_ctrl'] for row in valid]),
            ('delta_flip_minus_ctrl', [f - c for f, c in zip(delta_flip, delta_ctrl, strict=True)],
             'sf_minus_sctrl', [row['sf'] - row['sctrl'] for row in valid]),
            ('delta_flip_minus_ctrl', [f - c for f, c in zip(delta_flip, delta_ctrl, strict=True)],
             'Q_net', [row['Q_net'] for row in valid]),
        )
        for x_name, x, y_name, y in comparisons:
            for method, statistic in (('pearson', pearsonr), ('spearman', spearmanr)):
                coefficient, pvalue, status = correlation(x, y, statistic)
                yield {**context, 'scope': 'pooled' if stage[0] is None else 'checkpoint',
                       'polarity': polarity, 'x': x_name, 'y': y_name, 'correlation': method,
                       'n': len(x), 'submitted_n': len(cohort), 'coefficient': coefficient,
                       'p_value_nominal': pvalue, 'status': status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.results.resolve() == args.output.resolve():
        parser.error('Use separate input and output files')
    atomic_write(args.output, json_lines(length_correlations(read_jsonl(args.results))))


if __name__ == '__main__':
    main()

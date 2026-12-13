"""Read the frozen Section 3 caches. This module has no model dependencies."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / 'qwen35_section3_supplement_summary'
RUNS = ROOT / 'runs'
ARCHIVE = RUNS / 'section3-archive'
RUN = RUNS / 'section3-supplement'
KEY_COLUMNS = ('dataset', 'model_size', 'method', 'milestone')
DATASETS = ('slja', 'lexeval')
SIZES = ('4b', '9b')
METHODS = ('sft', 'dpo', 'grpo')
STAGES = tuple((d, s, m, k) for d in DATASETS for s in SIZES
               for m, k in [('base', 0), *((m, k) for m in METHODS for k in (25, 50, 100))])
DPO = tuple(key for key in STAGES if key[2] == 'dpo')
ENDPOINTS = tuple(key for key in STAGES if key[3] in (0, 100))


def key_fields(key):
    return dict(zip(KEY_COLUMNS, key))


def jsonl(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def csv_rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    if not records:
        raise ValueError(f'{path}: no rows to export')
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for r in records for key in r))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, restval='NA', lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: 'NA' if v is None else v for k, v in r.items()} for r in records)


def required(condition, description):
    if not condition:
        raise ValueError(description)


def measurements(run=RUN):
    by_stage = defaultdict(dict)
    for r in jsonl(run / 'measurement_questions.jsonl'):
        key = tuple(r[k] for k in KEY_COLUMNS)
        q = r['question_id']
        required(q not in by_stage[key], f'{key}: duplicate question {q}')
        by_stage[key][q] = r
    required(set(by_stage) == set(STAGES) and all(len(r) == 800 for r in by_stage.values()),
             'The frozen measurement cache must contain all 40 groups of 800 questions')
    return by_stage


def original_rollout(archive, key):
    dataset, size, method, milestone = key
    run = archive / 'runs' / (f'{dataset}-qwen' if method in ('base', 'sft') else f'qwen-{method}/{dataset}')
    if method == 'base':
        return run / 'mechanism' / size / 'test.jsonl'
    return run / 'evaluation' / size / f'checkpoint-{milestone:03d}' / 'test.jsonl'


def describe(values, name):
    values = [x for x in values if x is not None]
    if values:
        q1, med, q3 = (float(x) for x in np.quantile(values, [.25, .5, .75], method='linear'))
        result = (mean(values), med, q1, q3, q3 - q1)
    else:
        result = (None,) * 5
    return {f'{name}_n': len(values), **{
        f'{name}_{suffix}': v for suffix, v in zip(('mean', 'median', 'q1', 'q3', 'iqr'), result)}}

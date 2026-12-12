"""Prepare and launch Qwen3.5 slot interventions on the frozen SLJA and LexEval tests."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from itertools import islice, product, zip_longest
import json
from math import isfinite
from pathlib import Path
import random
import re
import signal
from statistics import mean, median
import sys

from legal_rl.common import parse, prompt, read_jsonl, structured_slots
from legal_rl.intervene import DEFAULT_MAX_TOK_DIFF, PAIRED_CEQ_PROTOCOL
from legal_rl.mechanism import GROUPS, quadrant
from legal_rl.models.config import checkpoint_source
from legal_rl.structure import SLOTS, slot_pattern
from scripts.analyze_qwen_ceq_lengths import length_correlations
from scripts.audit_qwen_ceq_sources import audit_lexeval_exclusions
from scripts.run_qwen_dpo import lock_output
from scripts.run_slja_qwen import QUESTION_FIELDS, Job, atomic_write, handle_term, run_jobs, runtime_env
from scripts.validate_qwen_ceq import (
    FORMAL_ROOT, STAGE_FIELDS, check_backfill, get_tokenizer, json_lines, length_balance, load_formal_pool, stage_key,
)


DATASETS = ('slja', 'lexeval')
MODELS = ('4b', '9b')
METHODS = ('base', 'sft', 'dpo', 'grpo')
MILESTONES = (0, 25, 50, 100)
ROOT = Path('runs/qwen-ceq')


def freeze(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'{path} differs from the current input or settings. Choose a new output directory.')
    else:
        atomic_write(path, content)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def stage_source(dataset, model, method, milestone):
    sft_run = Path('runs') / f'{dataset}-qwen'
    if method == 'base':
        return sft_run / 'mechanism' / model / 'test.jsonl', None
    tag = f'checkpoint-{milestone:03d}'
    run = sft_run if method == 'sft' else Path('runs') / f'qwen-{method}' / dataset
    return run / 'evaluation' / model / tag / 'test.jsonl', run / method / model / tag


def index_test(path):
    rows = read_jsonl(path)
    indexed = {row['id']: (line, row) for line, row in enumerate(rows, 1)}
    if len(indexed) != len(rows) or len(rows) != 800 or any(
        row['split'] != 'test' or row['id'] != row['question_id'] for row in rows
    ):
        raise ValueError(f'{path}: expected 800 unique locked test questions')
    return indexed


def slot_texts(row):
    completion = row['completion']
    try:
        ends = structured_slots(completion)
    except ValueError:
        return {}
    result = {}
    for slot in SLOTS:
        start = re.search(slot_pattern(slot), completion, re.I).start()
        original = completion[start:ends[slot]]
        match = re.match(rf'{slot_pattern(slot)}\s*(yes|no)\s*[:：](.*)', original, re.I | re.S)
        if match and match[2].strip():
            result[slot] = original
    return result


def sample_cohorts(cohorts, quota, redistribute):
    if not redistribute:
        return [row for cohort in cohorts.values() for row in cohort[:quota]]
    selected = []
    for correct in (True, False):
        queues = [cohorts[group, correct] for group in GROUPS]
        ordered = (row for frame in zip_longest(*queues) for row in frame if row is not None)
        selected.extend(islice(ordered, quota * len(GROUPS)))
    return selected


def prepare_stage(dataset, model, method, milestone, base, ordered_ids, groups, quota,
                  exclusions_by_id=None, redistribute=False):
    source, checkpoint = stage_source(dataset, model, method, milestone)
    values = base if checkpoint is None else index_test(source)
    model_path, adapter, _, checkpoint_id, kind = checkpoint_source(
        checkpoint, next(iter(base.values()))[1]['model'], None)
    if not Path(model_path, 'config.json').is_file():
        raise FileNotFoundError(Path(model_path, 'config.json'))
    if checkpoint is not None:
        if kind != 'lora' or not (checkpoint / 'adapter_model.safetensors').is_file():
            raise ValueError(f'{checkpoint}: expected a saved LoRA checkpoint')
    if values.keys() != base.keys():
        raise ValueError(f'{source}: question IDs differ from the locked baseline')

    candidates, available, exclusions = defaultdict(list), Counter(), Counter()
    stage = dict(zip(STAGE_FIELDS, (dataset, model, method, milestone)))
    for key in ordered_ids:
        line, row = values[key]
        if any(row[field] != base[key][1][field] for field in QUESTION_FIELDS):
            raise ValueError(f'{source}: locked question contents differ for {key}')
        if (row['model'], row['checkpoint_adapter'], row['checkpoint']) != (model_path, adapter, checkpoint_id):
            raise ValueError(f'{source}: checkpoint metadata differs for {key}')
        _, prediction = parse(row['completion'], row['labels'])
        if prediction != row['prediction'] or row['correct'] != (prediction == row['answer']):
            raise ValueError(f'{source}: saved strict prediction differs for {key}')
        if exclusions_by_id and key in exclusions_by_id:
            exclusions[exclusions_by_id[key]] += 1
            continue
        group = groups.get(key)
        if group is None:
            exclusions['unclassified_base'] += 1
            continue
        if prediction is None:
            exclusions['invalid_final'] += 1
            continue
        slots = slot_texts(row)
        if not slots:
            exclusions['no_reviewable_binary_slot'] += 1
            continue
        stratum = group, bool(row['correct'])
        available[stratum] += 1
        cohort = candidates[stratum]
        if redistribute or len(cohort) < quota:
            candidate_id = '/'.join(map(str, (*stage.values(), key)))
            cohort.append({**{field: row[field] for field in (*QUESTION_FIELDS, 'id', 'task', 'completion',
                                                               'prediction', 'correct')},
                           **stage, 'candidate_id': candidate_id, 'base_quadrant': group,
                           'model': model_path, 'adapter': adapter, 'checkpoint': checkpoint_id,
                           'slot_texts': slots, 'source_path': str(source), 'source_line': line})
    selected = sample_cohorts(candidates, quota, redistribute)
    selected_counts = Counter((row['base_quadrant'], row['correct']) for row in selected)
    strata = [dict(base_quadrant=group, saved_correct=correct, available=available[group, correct],
                   selected=selected_counts[group, correct])
              for group, correct in product(GROUPS, (True, False))]
    return selected, {**stage, 'source_path': str(source), 'source_sha256': digest(source),
                      'strata': strata, 'excluded': dict(exclusions)}


def formal_mother(candidates):
    mother_fields = (*STAGE_FIELDS, 'candidate_id', 'question_id', 'case_id', 'base_quadrant',
                     'text', 'labels', 'answer', 'prediction', 'slot', 'orig', 'tok_orig', 'tok_slot_orig',
                     'r_i', 'polarity', 'completion')
    tokenizers = {}
    for row in candidates:
        tokenizer = get_tokenizer(row['model'], tokenizers)
        slot = next(slot for slot in ('rule', 'exception', 'facts') if slot in row['slot_texts'])
        orig = row['slot_texts'][slot]
        end = structured_slots(row['completion'])[slot]
        rendered = prompt(row, tokenizer)
        row.update(slot=slot, orig=orig, r_i=int(row['correct']), polarity='adv' if row['correct'] else 'fix',
                   tok_orig=len(tokenizer.encode(rendered + row['completion'][:end], add_special_tokens=False)),
                   tok_slot_orig=len(tokenizer.encode(orig, add_special_tokens=False)))
        yield {field: row[field] for field in mother_fields}


def prepare(args):
    all_candidates, coverage = [], []
    audit = []
    if args.formal and 'lexeval' in args.datasets:
        audit = audit_lexeval_exclusions(args.lexeval_raw, Path('data/LexEval/test.jsonl'),
                                         Path('runs/lexeval-v1/data/test.jsonl'))
    exclusions = {finding['question_id']: finding['reason'] for finding in audit}
    for dataset, model in product(args.datasets, args.models):
        base_path, _ = stage_source(dataset, model, 'base', 0)
        base = index_test(base_path)
        directory = base_path.parent
        frozen_data = Path('runs') / f'{dataset}-v1' / 'data'
        frozen_test = read_jsonl(frozen_data / 'test.jsonl')
        if len(frozen_test) != len(base) or any(
            any(rollout[field] != question[field] for field in QUESTION_FIELDS)
            for (_, rollout), question in zip(base.values(), frozen_test)
        ):
            raise ValueError(f'{base_path}: baseline differs from the frozen test split')
        threshold_path = directory / 'dev-threshold.json'
        threshold = json.loads(threshold_path.read_text(encoding='utf-8'))
        if digest(frozen_data / 'dev.jsonl') != threshold['dev_source_sha256']:
            raise ValueError(f'{threshold_path}: development source changed')
        cutoff = threshold['ccr_auc_threshold']
        dev = read_jsonl(directory / 'dev.jsonl')
        valid_aucs = [row['CCR_AUC'] for row in dev if row['ccr_status'] == 'ok']
        if (len(dev), len(valid_aucs), median(valid_aucs)) != (threshold['dev_rows'], threshold['valid_ccr'], cutoff):
            raise ValueError(f'{threshold_path}: development rollout counts or median differ')
        groups = {key: quadrant(row['ECI'], row['CCR_AUC'], cutoff) for key, (_, row) in base.items()
                  if row['eci_status'] == row['ccr_status'] == 'ok'}
        ordered_ids = sorted(base)
        random.Random(args.seed).shuffle(ordered_ids)
        combinations = [(method, milestone) for method, milestone in product(args.methods, args.milestones)
                        if (method == 'base') == (milestone == 0)]
        for method, milestone in combinations:
            selected, stats = prepare_stage(dataset, model, method, milestone, base, ordered_ids, groups,
                                            args.per_stratum, exclusions, args.formal)
            all_candidates.extend(selected)
            coverage.append({**stats, 'base_ccr_threshold': cutoff,
                             'base_dev_sha256': threshold['dev_source_sha256']})
    if not all_candidates:
        raise ValueError('No eligible candidates. Check the selected methods and milestones.')
    manifest = dict(seed=args.seed, per_stratum=args.per_stratum, stages=coverage)
    if args.formal:
        mother = list(formal_mother(all_candidates))
        manifest.update(protocol=PAIRED_CEQ_PROTOCOL, sample_unit='checkpoint_question_slot',
                        selection='checkpoint_stratified_correctness_base_quadrant_with_same_polarity_backfill',
                        lex_eval_exclusions=dict(Counter(exclusions.values())),
                        legacy_backfill_used=False)
        with lock_output(args.output):
            freeze(args.output / 'candidates.jsonl', json_lines(all_candidates))
            freeze(args.output / 'mother.jsonl', json_lines(mother))
            freeze(args.output / 'lexeval_exclusions.jsonl', json_lines(audit))
            freeze(args.output / 'coverage.json', (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode())
        print(f'{args.output}: {len(mother)} unfilled formal candidates across {len(coverage)} checkpoint groups')
        return
    review = [dict(candidate_id=row['candidate_id'],
                   slot='rule' if 'rule' in row['slot_texts'] else next(iter(row['slot_texts'])),
                   kind='harmful' if row['correct'] else 'corrective',
                   flip_reason='', control_reason='', source='') for row in all_candidates]
    review_content = json_lines(review)
    with lock_output(args.output):
        freeze(args.output / 'candidates.jsonl', json_lines(all_candidates))
        freeze(args.output / 'review.template.jsonl', review_content)
        freeze(args.output / 'coverage.json', (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode())
        reviewed = args.output / 'reviewed.jsonl'
        if not reviewed.exists() and not reviewed.is_symlink():
            atomic_write(reviewed, review_content)
    print(f'{args.output}: {len(all_candidates)} candidates across {len(coverage)} checkpoint groups')


def selected_groups(args):
    filters = (('dataset', 'dataset'), ('model', 'model_size'), ('method', 'method'), ('milestone', 'milestone'))
    methods = getattr(args, 'methods', None)

    def selected(row):
        return (methods is None or row['method'] in methods) and all(
            getattr(args, arg) is None or getattr(args, arg) == row[field] for arg, field in filters
        )

    if args.command == 'run':
        candidates, _ = load_formal_pool(args.prepared)
        if not args.reviews.is_file():
            raise FileNotFoundError(f'{args.reviews} is missing. Supply the accepted.jsonl from backfill validation.')
        reviews = read_jsonl(args.reviews)
        ids = {row['candidate_id'] for row in reviews}
        if len(ids) != len(reviews) or not ids <= candidates.keys():
            raise ValueError(f'{args.reviews}: duplicate or unknown candidate IDs')
        tokenizers = {}
        rows = [check_backfill(candidates[row['candidate_id']], row, tokenizers, args.max_tok_diff)
                for row in reviews if selected(candidates[row['candidate_id']])]
    else:
        items = read_jsonl(args.prepared / 'candidates.jsonl')
        if len({row['candidate_id'] for row in items}) != len(items):
            raise ValueError('Duplicate prepared candidate IDs')
        rows = [row for row in items if args.slot in row['slot_texts'] and selected(row)]
    groups = defaultdict(list)
    for row in rows:
        groups[stage_key(row)].append(row)
    if not groups:
        raise ValueError('No reviewed triplets or pilot candidates match the selected checkpoint filters.')
    if args.command == 'pilot':
        for key, rows in groups.items():
            saved_correct = [row for row in rows if row['correct']]
            saved_wrong = [row for row in rows if not row['correct']]
            groups[key] = [row for pair in zip_longest(saved_correct, saved_wrong)
                           for row in pair if row is not None][:args.take]
    return groups


def plan_jobs(args, groups, gpus):
    verified = args.command == 'run'
    jobs = []
    for index, (key, rows) in enumerate(groups.items()):
        dataset, model, method, milestone = key
        folder = args.output / dataset / model / method / f'checkpoint-{milestone:03d}'
        source, target = folder / 'input.jsonl', folder / 'interventions.jsonl'
        metadata = rows[0]
        if any((row['model'], row['adapter']) != (metadata['model'], metadata['adapter']) for row in rows):
            raise ValueError(f'{source}: mixed model weights in one worker')
        command = [sys.executable, '-m', 'legal_rl.intervene', '--model', metadata['model'],
                   '--device', 'cuda:0', '--data', source, '--output', target,
                   '--tau', str(args.tau), '--max-new-tokens', str(args.max_new_tokens),
                   '--seed', str(args.seed), '--resume']
        if metadata['adapter']:
            command += ['--adapter', metadata['adapter']]
        command += ['--paired-ceq', '--max-tok-diff', str(args.max_tok_diff)] if verified else ['--slot', args.slot]
        jobs.append((Job((gpus[index % len(gpus)],), tuple(command), folder / 'worker.log'), source, target, rows))
    return jobs


def summarize(rows):
    cohorts = defaultdict(list)
    for row in rows:
        stage = stage_key(row)
        cohorts[(*stage, 'all')].append(row)
        cohorts[(*stage, row['base_quadrant'])].append(row)
    output = []
    for (*stage, group), cohort in cohorts.items():
        valid = [row for row in cohort if row['intervention_status'] == 'ok']
        arm_statuses = {arm: dict(Counter(row['arm_statuses'][arm] for row in cohort))
                        for arm in ('original', 'flip', 'control')}
        summary = {**dict(zip(STAGE_FIELDS, stage)), 'record_type': 'summary', 'kind': 'paired_ceq',
                   'task': cohort[0]['task'], 'checkpoint': cohort[0]['checkpoint'],
                   'protocol': PAIRED_CEQ_PROTOCOL, 'base_quadrant': group,
                   'n': len(cohort), 'valid': len(valid), 'coverage': len(valid) / len(cohort),
                   'arm_status_counts': arm_statuses,
                   'arm_valid_n': {arm: counts.get('ok', 0) for arm, counts in arm_statuses.items()},
                   'submitted_length_balance': length_balance(cohort),
                   'paired_valid_length_balance': length_balance(valid)}
        for metric in ('C', 'E', 'Q', 'Q_ctrl'):
            values = [row[metric] for row in valid if row[metric] is not None]
            summary[metric] = mean(values) if values else None
            summary[f'{metric}_n'] = len(values)
        summary['Q_net'] = summary['Q'] - summary['Q_ctrl'] if valid else None
        summary['Q_net_n'] = len(valid)
        output.append(summary)
    return output


def summarize_pilot(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[stage_key(row)].append(row)
    for stage, cohort in groups.items():
        valid = [row for row in cohort if row['intervention_status'] == 'ok']
        summary = {**dict(zip(STAGE_FIELDS, stage)), 'protocol': 'exploratory_binary_slot_flip',
                   'n': len(cohort), 'valid': len(valid),
                   'status_counts': dict(Counter(row['intervention_status'] for row in cohort))}
        for metric, subset in (
            ('C', [row for row in valid if row['correct']]),
            ('E', [row for row in valid if not row['correct']]),
            ('Q', valid),
        ):
            summary[metric] = mean(row[metric] for row in subset) if subset else None
            summary[f'{metric}_n'] = len(subset)
        yield summary


def launch(args):
    groups = selected_groups(args)
    gpus = [gpu.strip() for gpu in args.gpus.split(',')]
    if not all(gpus) or len(set(gpus)) != len(gpus):
        raise ValueError('--gpus must list distinct CUDA device IDs')
    jobs = plan_jobs(args, groups, gpus)
    manifest = dict(mode=args.command, tau=args.tau, max_new_tokens=args.max_new_tokens, seed=args.seed,
                    inputs={str(source.relative_to(args.output)): sha256(json_lines(rows)).hexdigest()
                            for _, source, _, rows in jobs})
    if args.command == 'pilot':
        manifest['slot'] = args.slot
    else:
        manifest['protocol'] = PAIRED_CEQ_PROTOCOL
        manifest['max_tok_diff'] = args.max_tok_diff
        manifest['submitted_length_balance'] = length_balance([row for cohort in groups.values() for row in cohort])
    print(f'{args.command}: {sum(len(rows) for rows in groups.values())} questions in {len(jobs)} groups')
    env = runtime_env()
    if args.dry_run:
        run_jobs([job for job, *_ in jobs], env, True)
        return
    with lock_output(args.output):
        freeze(args.output / 'run.json', (json.dumps(manifest, indent=2) + '\n').encode())
        for _, source, _, rows in jobs:
            freeze(source, json_lines(rows))
        for start in range(0, len(jobs), len(gpus)):
            run_jobs([job for job, *_ in jobs[start:start + len(gpus)]], env, False)
        results = []
        for _, _, target, expected in jobs:
            rows = read_jsonl(target)
            if [row['candidate_id'] for row in rows] != [row['candidate_id'] for row in expected]:
                raise ValueError(f'{target}: output IDs do not match the frozen input')
            results.extend(rows)
        atomic_write(args.output / 'interventions.jsonl', json_lines(results))
        if args.command == 'run':
            atomic_write(args.output / 'behavior.summary.jsonl', json_lines(summarize(results)))
            atomic_write(args.output / 'length_correlations.jsonl', json_lines(length_correlations(results)))
        else:
            atomic_write(args.output / 'pilot.summary.jsonl', json_lines(summarize_pilot(results)))
            print(f'Pilot statuses: {dict(Counter(row["intervention_status"] for row in results))}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    sample = commands.add_parser('prepare', help='Create stratified candidate and review files on CPU')
    sample.add_argument('--output', type=Path)
    sample.add_argument('--formal', action='store_true', help='Export an unfilled Plan A mother file')
    sample.add_argument('--lexeval-raw', type=Path, default=Path.home() / 'datasets' / 'LexEval' / 'LexEval')
    sample.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    sample.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    sample.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    sample.add_argument('--milestones', nargs='+', type=int, choices=MILESTONES)
    sample.add_argument('--per-stratum', type=int, help='Per polarity and base quadrant quota before same-polarity backfill')
    sample.add_argument('--seed', type=int, default=42)
    for name in ('run', 'pilot'):
        run = commands.add_parser(name)
        run.add_argument('--prepared', type=Path, default=FORMAL_ROOT if name == 'run' else ROOT / 'prepared')
        run.add_argument('--output', type=Path, default=ROOT / name)
        run.add_argument('--dataset', choices=DATASETS)
        run.add_argument('--model', choices=MODELS)
        method_filter = run.add_mutually_exclusive_group()
        method_filter.add_argument('--method', choices=METHODS)
        method_filter.add_argument('--methods', nargs='+', choices=METHODS)
        run.add_argument('--milestone', choices=MILESTONES, type=int)
        run.add_argument('--gpus', default='0')
        run.add_argument('--tau', type=float, default=1.0)
        run.add_argument('--max-new-tokens', type=int, default=512)
        run.add_argument('--seed', type=int, default=42)
        run.add_argument('--dry-run', action='store_true')
        if name == 'run':
            run.add_argument('--reviews', type=Path, required=True)
            run.add_argument('--max-tok-diff', type=int, default=DEFAULT_MAX_TOK_DIFF)
        else:
            run.add_argument('--slot', choices=SLOTS, default='rule')
            run.add_argument('--take', type=int, default=2, help='Unreviewed pilot questions per checkpoint')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, handle_term)
    try:
        if args.command == 'prepare':
            if args.output is None:
                args.output = FORMAL_ROOT if args.formal else ROOT / 'prepared'
            if args.milestones is None:
                args.milestones = MILESTONES if args.formal else (0, 100)
            if args.per_stratum is None:
                args.per_stratum = 12 if args.formal else 4
            if args.per_stratum < 1:
                parser.error('--per-stratum must be positive')
            if any(len(set(values)) != len(values) for values in
                   (args.datasets, args.models, args.methods, args.milestones)):
                parser.error('Repeated dataset, model, method or milestone')
            prepare(args)
        else:
            if not isfinite(args.tau) or args.tau <= 0 or args.max_new_tokens < 1 or getattr(args, 'take', 1) < 1:
                parser.error('tau and generation limits must be positive')
            if getattr(args, 'max_tok_diff', 0) < 0:
                parser.error('max-tok-diff must be nonnegative')
            launch(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()

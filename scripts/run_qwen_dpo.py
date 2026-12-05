"""Train Qwen3.5-4B/9B with DPO and measure ECI/CCR on SLJA and LexEval."""
import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
import fcntl
from importlib import import_module
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from transformers import AutoTokenizer

from legal_rl.analyze import checkpoint_comparison
from legal_rl.common import parse, read_jsonl
from legal_rl.models.config import read_config
from legal_rl.post_train import DEFAULT_CONFIG, checkpoint_milestones, encode_training_row
from legal_rl.prepare_slja import ANY_SLOT, LOCAL_NEGATIVE_CHANGES, MARKERS, canonical_completion, sha256
from legal_rl.splits import validate_disjoint
from legal_rl.training_data import load_training_rows
from scripts.run_slja_qwen import (
    Job, MILESTONES, MODEL_DIRS, QUESTION_FIELDS, ROOT, atomic_write, gpu_usage,
    handle_term, rollout_batch, run_jobs, runtime_env,
)


DATASETS = ('slja', 'lexeval')
HELD_OUT = ('probe', 'dev', 'test')
RANKS = 2
DPO_CONFIG = ROOT / 'configs/training/dpo.yaml'
SFT_PROGRESS = ROOT / 'runs/lexeval-qwen/pipeline.json'
POLL_SECONDS = 5
# The idle A100s on this host report 3 MiB each.
IDLE_MEMORY_MIB = 3
ALIGNMENT_FIELDS = ('question_id', 'case_id', 'task_type', 'sample_id', 'labels', 'answer', 'prompt')
TRAINING_FIELDS = ('seed', 'gradient_accumulation_steps', 'max_seq_length', 'gradient_checkpointing',
                   'learning_rate', 'finetune', 'lora', 'mixed_precision')


@dataclass(frozen=True)
class Experiment:
    name: str
    output: Path
    models: Path
    dry_run: bool
    python: str = sys.executable

    @property
    def data(self):
        return ROOT / 'runs' / f'{self.name}-v1' / 'data'

    @property
    def sft_run(self):
        return ROOT / 'runs' / f'{self.name}-qwen'


def check_file(path, digest):
    if sha256(path) != digest:
        raise ValueError(f'{path} differs from the frozen data audit')
    return path


def lexeval_preferences(sft, source):
    by_id = {row['question_id']: row for row in source}
    if len(by_id) != len(source):
        raise ValueError('Duplicate question IDs in LexEval preference source')
    pairs = []
    for item in sft:
        question = item['question_id']
        raw = by_id[question]
        if any(item[key] != raw[key] for key in ('sample_id', 'task_type', 'labels', 'answer')):
            raise ValueError(f'{question}: source metadata differs from aligned LexEval SFT')
        chosen, rejected = (canonical_completion(raw[key], item['labels']) for key in ('chosen', 'rejected'))
        kind = raw['meta']['negative_type']
        changed = tuple(slot for slot, before, after in zip(
            MARKERS, ANY_SLOT.split(chosen)[2::2], ANY_SLOT.split(rejected)[2::2]) if before != after)
        if (chosen == rejected or kind not in ('hard', *LOCAL_NEGATIVE_CHANGES)
                or (parse(rejected, item['labels'])[1] == item['answer']) != (kind == 'shortcut')
                or (kind in LOCAL_NEGATIVE_CHANGES and changed != LOCAL_NEGATIVE_CHANGES[kind])):
            raise ValueError(f'{question}: invalid LexEval preference pair')
        pair = dict(item, chosen=chosen, rejected=rejected,
                    meta={**item['meta'], 'negative_type': kind, 'negative_source': raw['meta']['negative_source']})
        del pair['response']
        pairs.append(pair)
    return pairs


def validate_alignment(sft, pairs):
    if not pairs or len(sft) != len(pairs) or any(
        any(item[key] != pair[key] for key in ALIGNMENT_FIELDS) or item['response'] != pair['chosen']
        for item, pair in zip(sft, pairs)
    ):
        raise ValueError('DPO and existing SFT must use the same ordered questions, prompts and chosen responses')


def preflight(exp, tokenizers, common):
    audit = json.loads((exp.data / 'audit.json').read_text())
    names = ['sft_dpo_aligned.jsonl', *(f'{split}.jsonl' for split in HELD_OUT)]
    if exp.name == 'slja':
        names.append('dpo.jsonl')
    paths = {name: check_file(exp.data / name, audit['view_sha256'][name]) for name in names}
    sft_path = paths['sft_dpo_aligned.jsonl']
    sft = read_jsonl(sft_path)
    held_out = {split: paths[f'{split}.jsonl'] for split in HELD_OUT}
    held_out_rows = {split: read_jsonl(path) for split, path in held_out.items()}
    if exp.name == 'lexeval':
        raw = check_file(ROOT / 'data/LexEval/dpo.jsonl', audit['source_sha256']['dpo.jsonl'])
        pairs = lexeval_preferences(sft, read_jsonl(raw))
    else:
        pairs, _ = load_training_rows(paths['dpo.jsonl'], 'dpo', held_out)
    validate_alignment(sft, pairs)
    validate_disjoint({'train': pairs, **held_out_rows})

    steps, remainder = divmod(len(pairs), RANKS * common['gradient_accumulation_steps'])
    if remainder:
        raise ValueError(f'{exp.name}: one pass does not fill an integer number of optimizer steps')
    baseline = {}
    for model, tokenizer in tokenizers.items():
        weights = str((exp.models / MODEL_DIRS[model]).resolve())
        sft_config = json.loads((exp.sft_run / 'sft' / model / 'config.json').read_text())
        expected = dict(method='sft', model=weights, data=str(sft_path), steps=steps, world_size=RANKS,
                        dataset_rows=len(pairs), **{key: common[key] for key in TRAINING_FIELDS})
        if any(sft_config[key] != value for key, value in expected.items()):
            raise ValueError(f'{exp.name}/{model}: existing SFT differs from the planned same-base, same-data run')

        model_rows = {}
        for split in ('dev', 'test'):
            path = exp.sft_run / 'mechanism' / model / f'{split}.jsonl'
            rows = read_jsonl(path)
            if len(rows) != len(held_out_rows[split]) or any(
                row['model'] != weights or any(row[key] != item[key] for key in QUESTION_FIELDS)
                for row, item in zip(rows, held_out_rows[split])
            ):
                raise ValueError(f'{path} differs from the frozen split or base model')
            model_rows[split] = rows
        checkpoint_comparison(model_rows['dev'], model_rows['test'], model_rows['test'], 0, None, ())
        baseline[model] = model_rows
        config = dict(method='dpo', max_seq_length=common['max_seq_length'])
        max_lengths = [0, 0]
        for row in pairs:
            _, prompt, suffixes = encode_training_row(row, tokenizer, config)
            max_lengths = [max(maximum, len(prompt) + len(suffix))
                           for maximum, suffix in zip(max_lengths, suffixes)]
        print(f'{exp.name}/{model}: {len(pairs)} pairs, {steps} optimizer steps, '
              f'max chosen/rejected tokens {max_lengths}', flush=True)

    counts = Counter(row['meta']['negative_type'] for row in pairs)
    print(f'{exp.name}: negative types {dict(counts)}', flush=True)
    return pairs, held_out, steps, baseline


def write_rows(path, rows):
    atomic_write(path, ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode())


def check_completed_training(target, expected):
    config = json.loads((target / 'config.json').read_text())
    total = json.loads((target / 'budget.json').read_text())
    milestones = checkpoint_milestones(expected['steps'])
    if (any(config[key] != value for key, value in expected.items())
            or total['optimizer_steps'] != expected['steps']
            or total['num_train_samples'] != expected['dataset_rows']):
        raise ValueError('training configuration or budget differs from the planned run')
    for percent, step in milestones.items():
        checkpoint = target / f'checkpoint-{percent:03d}'
        manifest = json.loads((checkpoint / 'checkpoint.json').read_text())
        expected_manifest = dict(kind='lora' if percent else 'base', base_model=expected['model'],
                                 milestone=percent, completed_steps=step)
        if manifest != expected_manifest or not (checkpoint / 'budget.json').is_file():
            raise ValueError(f'{checkpoint}: incomplete checkpoint')
        if percent and not all((checkpoint / name).is_file()
                               for name in ('adapter_config.json', 'adapter_model.safetensors')):
            raise ValueError(f'{checkpoint}: missing adapter weights or configuration')


def train(exp, gpus, env, pairs, held_out, steps, common):
    source = exp.output / 'data' / 'dpo.jsonl'
    config = exp.output / 'dpo' / 'config.json'
    settings = {**read_config(DPO_CONFIG), 'other_splits': {k: str(v) for k, v in held_out.items()}}
    if settings['method'] != 'dpo' or settings['reference_model'] is not None:
        raise ValueError(f'{DPO_CONFIG} must configure DPO with the base model as the reference')
    if not exp.dry_run:
        if source.exists():
            if read_jsonl(source) != pairs:
                raise ValueError(f'{source} differs from the frozen DPO input. Use a new --output directory.')
        else:
            write_rows(source, pairs)
        load_training_rows(source, 'dpo', held_out)
        atomic_write(config, (json.dumps(settings, indent=2) + '\n').encode())

    jobs = []
    for index, (model, folder) in enumerate(MODEL_DIRS.items()):
        weights = (exp.models / folder).resolve()
        target = exp.output / 'dpo' / model
        if not exp.dry_run and target.exists() and any(target.iterdir()):
            expected = dict(method='dpo', model=str(weights), data=str(source), world_size=RANKS,
                            dataset_rows=len(pairs), steps=steps, reference_model=None,
                            beta=settings['beta'], **{key: common[key] for key in TRAINING_FIELDS})
            try:
                check_completed_training(target, expected)
            except (KeyError, OSError, ValueError) as error:
                raise ValueError(f'{target} cannot be reused ({error}). Use a new --output directory.') from error
            print(f'Reusing completed DPO at {target}', flush=True)
            continue
        command = (exp.python, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                   f'--nproc-per-node={RANKS}', '-m', 'legal_rl.post_train', '--config', config,
                   '--model-config', f'configs/models/qwen35-{model}.yaml', '--model', weights,
                   '--data', source, '--output', target, '--device', 'cuda', '--mixed-precision', 'bf16',
                   '--steps', str(steps))
        jobs.append(Job(gpus[index * RANKS:(index + 1) * RANKS], command, target.with_suffix('.log')))
    run_jobs(jobs, env, exp.dry_run)


def record_stage(exp, stage, milestone=None):
    if not exp.dry_run:
        value = dict(stage=stage, dataset=exp.name, method='dpo', milestone=milestone)
        atomic_write(exp.output / 'pipeline.json', (json.dumps(value, indent=2) + '\n').encode())


def evaluate(exp, gpus, env, baseline):
    for percent in MILESTONES:
        record_stage(exp, 'checkpoint_evaluation', percent)
        tag = f'checkpoint-{percent:03d}'
        folders = {model: exp.output / 'evaluation' / model / tag for model in MODEL_DIRS}
        checkpoints = {model: exp.output / 'dpo' / model / tag for model in MODEL_DIRS}
        targets = {model: folder / 'test.jsonl' for model, folder in folders.items()}
        if percent and (exp.dry_run or not all(path.is_file() for path in targets.values())):
            rollout_batch(exp, gpus, env, 'test', targets, checkpoints)
        for model, folder in folders.items():
            target = folder / 'migration.jsonl'
            if exp.dry_run:
                print(f'{exp.name}/{model}/{tag}: compare with existing base dev/test → {target}', flush=True)
                continue
            base = baseline[model]
            rows = read_jsonl(targets[model]) if percent else base['test']
            if percent and any(row['checkpoint'] != str(checkpoints[model]) for row in rows):
                raise ValueError(f'{targets[model]} does not come from {checkpoints[model]}')
            budget = json.loads((checkpoints[model] / 'budget.json').read_text())
            write_rows(target, checkpoint_comparison(base['dev'], base['test'], rows, percent, budget, ()))
            print(f'{exp.name}/{model}/{tag}: {target}', flush=True)


def lock_output(output):
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise RuntimeError(f'Another DPO launcher is using {output}') from error
    return lock


def wait_for_sft(progress, gpus):
    previous = None
    while True:
        try:
            state = json.loads(progress.read_text(encoding='utf-8'))
            stage = state.get('stage') if isinstance(state, dict) else None
        except (OSError, ValueError):
            stage = None

        if stage != 'complete':
            status = f'Waiting for {progress.parent.name} SFT evaluation ({stage or "status unavailable"})'
        else:
            try:
                busy = gpu_usage(gpus, idle_memory_mib=IDLE_MEMORY_MIB)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                status = f'Waiting for GPU status ({error})'
            else:
                if not busy:
                    print(f'SFT evaluation complete and GPUs {", ".join(gpus)} idle. Starting DPO.', flush=True)
                    return
                status = f'SFT evaluation complete. Waiting for GPUs {", ".join(busy)}'

        if status != previous:
            print(status, flush=True)
            previous = status
        time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=(*DATASETS, 'both'), default='both')
    parser.add_argument('--gpus', default=os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3')
    parser.add_argument('--models', type=Path, default=Path.home() / 'models')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/qwen-dpo')
    parser.add_argument('--dry-run', action='store_true', help='Validate inputs on CPU and preview GPU jobs')
    parser.add_argument('--wait-for-sft', action='store_true',
                        help='Wait for LexEval SFT evaluation to finish and the selected GPUs to become idle')
    args = parser.parse_args()
    gpus = tuple(gpu.strip() for gpu in args.gpus.split(','))
    if len(gpus) != RANKS * len(MODEL_DIRS) or len(set(gpus)) != len(gpus) or not all(gpus):
        parser.error('--gpus requires four distinct device IDs')
    datasets = DATASETS if args.dataset == 'both' else (args.dataset,)
    output = args.output.expanduser().resolve()
    models = args.models.expanduser().resolve()
    protected = [ROOT / 'data', models]
    for dataset in DATASETS:
        exp = Experiment(dataset, output / dataset, models, args.dry_run)
        protected.extend((exp.sft_run, exp.data.parent))
    protected = [path.resolve() for path in protected]
    output_paths = [output, *((output / name).resolve() for name in datasets)]
    if any(target.is_relative_to(path) or path.is_relative_to(target)
           for target in output_paths for path in protected):
        parser.error('--output must be separate from SFT runs, prepared data and model weights')
    signal.signal(signal.SIGTERM, handle_term)

    try:
        import_module('transformers.models.qwen3_5.modeling_qwen3_5')
        env = {**runtime_env(), 'PYTHONPATH': os.environ.get('PYTHONPATH', ''), 'PYTHONDONTWRITEBYTECODE': '1'}
        os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
        common = read_config(DEFAULT_CONFIG)
        if common['finetune'] != 'lora' or common['mixed_precision'] != 'bf16':
            raise ValueError(f'{DEFAULT_CONFIG} must use BF16 LoRA for this comparison')
        experiments = [Experiment(name, output / name, models, args.dry_run) for name in datasets]
        tokenizers = {model: AutoTokenizer.from_pretrained(models / name, local_files_only=True)
                      for model, name in MODEL_DIRS.items()}
        prepared = [preflight(exp, tokenizers, common) for exp in experiments]
        with nullcontext() if args.dry_run else lock_output(output):
            for exp, (pairs, held_out, steps, baseline) in zip(experiments, prepared):
                if args.wait_for_sft and not args.dry_run:
                    wait_for_sft(SFT_PROGRESS, gpus)
                elif not args.dry_run:
                    busy = gpu_usage(gpus, idle_memory_mib=IDLE_MEMORY_MIB)
                    if busy:
                        raise RuntimeError(f'Wait until the selected GPUs are idle: {", ".join(busy)}')
                record_stage(exp, 'dpo')
                train(exp, gpus, env, pairs, held_out, steps, common)
                evaluate(exp, gpus, env, baseline)
                record_stage(exp, 'complete', 100)
    except KeyboardInterrupt:
        parser.exit(130, 'Interrupted. Worker processes stopped.\n')
    except (ImportError, KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

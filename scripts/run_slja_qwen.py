#!/usr/bin/env python3
"""Run the SLJA base measurements, SFT and checkpoint evaluation on four GPUs."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
from statistics import median
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRS = {'4b': 'Qwen3.5-4B', '9b': 'Qwen3.5-9B'}
SPLITS = ('dev', 'probe', 'train', 'test')
MILESTONES = (0, 25, 50, 100)
QUESTION_FIELDS = ('question_id', 'case_id', 'task_type', 'split', 'text', 'labels', 'answer')
GENERATION_ARGS = ('--temperature', '0', '--max-new-tokens', '512', '--seed', '42')
MEASURE_ARGS = ('--mechanism', '--protocol', 'replay', '--tau', '1.5', '--measure-points', '11', '--resume')


@dataclass(frozen=True)
class Job:
    gpus: tuple
    command: tuple
    log: Path


def runtime_env():
    env = os.environ.copy()
    paths = ['/tmp/flip-peft-verify', '/tmp/flip-gemma-runtime']
    pythonpath = [path for path in paths if Path(path).is_dir()]
    if env.get('PYTHONPATH'):
        pythonpath.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(pythonpath)
    for key, value in {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'OMP_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false',
                       'HF_HUB_OFFLINE': '1', 'PYTHONUNBUFFERED': '1'}.items():
        env.setdefault(key, value)
    return env


def run_jobs(jobs, env, dry_run):
    active = {}
    try:
        for job in jobs:
            gpus = ','.join(job.gpus)
            cmd = shlex.join(map(str, job.command))
            print(f'CUDA_VISIBLE_DEVICES={shlex.quote(gpus)} {cmd} >> {shlex.quote(str(job.log))} 2>&1', flush=True)
            if dry_run:
                continue
            job.log.parent.mkdir(parents=True, exist_ok=True)
            with job.log.open('ab') as log:
                process = subprocess.Popen(job.command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           env={**env, 'CUDA_VISIBLE_DEVICES': gpus}, start_new_session=True)
            active[process] = job.log
        while active:
            for process, log in list(active.items()):
                status = process.poll()
                if status is None:
                    continue
                del active[process]
                if status:
                    raise RuntimeError(f'Worker exited with status {status}. See {log}')
            if active:
                time.sleep(0.25)
    finally:
        for process in active:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in active:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(content)
    temp.replace(path)


def jsonl_lines(path):
    return [line for line in path.read_bytes().splitlines() if line.strip()]


def write_shards(source, directory, dry_run):
    lines = jsonl_lines(source)
    if len(lines) < 2:
        raise ValueError(f'{source} requires at least two rows for two GPUs per model')
    cut = (len(lines) + 1) // 2
    paths = [directory / f'{source.stem}-{index}.jsonl' for index in range(2)]
    if dry_run:
        return paths
    for path, shard in zip(paths, (lines[:cut], lines[cut:])):
        content = b'\n'.join(shard) + b'\n'
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f'{path} differs from the source split. Choose a new --output directory.')
        else:
            atomic_write(path, content)
    return paths


def merge_measurements(source, parts, target):
    lines = [line for path in parts for line in jsonl_lines(path)]
    rows = [json.loads(line) for line in lines]
    inputs = [json.loads(line) for line in jsonl_lines(source)]
    if len(rows) != len(inputs) or any(any(row[field] != item[field] for field in QUESTION_FIELDS)
                                      for row, item in zip(rows, inputs)):
        raise ValueError(f'{target}: shard results differ from the ordered source split')
    atomic_write(target, b'\n'.join(lines) + b'\n')
    if source.stem == 'dev':
        aucs = [row['CCR_AUC'] for row in rows if row['ccr_status'] == 'ok']
        if not aucs:
            raise ValueError(f'{target}: no valid development CCR-AUC values')
        threshold = dict(ccr_auc_threshold=median(aucs), dev_rows=len(rows), valid_ccr=len(aucs),
                         dev_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        atomic_write(target.with_name('dev-threshold.json'), (json.dumps(threshold, indent=2) + '\n').encode())


def rollout_batch(args, gpus, env, split, targets, checkpoints=None):
    source = args.data / f'{split}.jsonl'
    shards = write_shards(source, args.output / 'mechanism' / 'input', args.dry_run)
    jobs, results = [], []
    for model_index, (model, target) in enumerate(targets.items()):
        parts = []
        for shard_index, shard in enumerate(shards):
            part = target.parent / 'parts' / shard.name
            gpu = gpus[2 * model_index + shard_index]
            checkpoint = () if checkpoints is None else ('--checkpoint', checkpoints[model])
            scoring = () if checkpoints is not None and split == 'probe' else MEASURE_ARGS
            command = (args.python, '-m', 'legal_rl.rollouts', '--model-config', f'configs/models/qwen35-{model}.yaml',
                       '--model', args.models / MODEL_DIRS[model], *checkpoint, '--data', shard, '--output', part,
                       '--device', 'cuda:0', *GENERATION_ARGS, *scoring)
            jobs.append(Job((gpu,), command, part.with_suffix('.log')))
            parts.append(part)
        results.append((target, parts))
    run_jobs(jobs, env, args.dry_run)
    if not args.dry_run:
        for target, parts in results:
            merge_measurements(source, parts, target)


def measure(args, gpus, env, selection):
    splits = SPLITS if selection == 'all' else (selection,)
    for split in splits:
        source = args.data / f'{split}.jsonl'
        directory = args.output / 'mechanism'
        if split == 'test' and not args.dry_run:
            dev_hash = hashlib.sha256((args.data / 'dev.jsonl').read_bytes()).hexdigest()
            for model in MODEL_DIRS:
                threshold = directory / model / 'dev-threshold.json'
                if not threshold.is_file() or json.loads(threshold.read_text())['dev_source_sha256'] != dev_hash:
                    raise ValueError(f'{model}: run measure dev in this output directory before measure test')
        targets = {model: directory / model / f'{split}.jsonl' for model in MODEL_DIRS}
        rollout_batch(args, gpus, env, split, targets)
        summaries = []
        for target in targets.values():
            command = (args.python, '-m', 'legal_rl.analyze', 'mechanism-summary', '--data', target,
                       '--output', target.with_suffix('.summary.jsonl'))
            summaries.append(Job((), command, target.with_suffix('.summary.log')))
        run_jobs(summaries, env, args.dry_run)


def sft_training_jobs(args, gpus, model_selection, steps_override, reuse_complete=False):
    source = args.data / 'sft_dpo_aligned.jsonl'
    count = len(jsonl_lines(source))
    if not count:
        raise ValueError(f'{source} is empty')
    root = args.output / 'sft'
    config = root / 'config.yaml'
    models = list(MODEL_DIRS) if model_selection == 'both' else [model_selection]
    ranks = len(gpus) // len(models)
    steps = steps_override if steps_override is not None else math.ceil(count / ranks)
    jobs = []
    for index, model in enumerate(models):
        target = root / model
        if target.exists() and any(target.iterdir()):
            if reuse_complete and valid_training(target, args.models / MODEL_DIRS[model], source, steps, ranks):
                print(f'Reusing completed SFT at {target}', flush=True)
                continue
            raise ValueError(f'{target} is occupied. Choose a fresh --output directory for SFT.')
        command = (args.python, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                   f'--nproc-per-node={ranks}', '-m', 'legal_rl.post_train', '--config', config,
                   '--model-config', f'configs/models/qwen35-{model}.yaml', '--model', args.models / MODEL_DIRS[model],
                   '--data', source, '--output', target, '--device', 'cuda', '--mixed-precision', 'bf16',
                   '--steps', str(steps))
        jobs.append(Job(gpus[index * ranks:(index + 1) * ranks], command, root / f'{model}.log'))
    return jobs, config


def valid_training(target, weights, source, steps, ranks):
    config, budget = target / 'config.json', target / 'budget.json'
    if not config.is_file() or not budget.is_file():
        return False
    values = json.loads(config.read_text())
    total = json.loads(budget.read_text())
    return (values['method'] == 'sft' and values['model'] == str(weights.resolve())
            and values['data'] == str(source) and values['world_size'] == ranks
            and values['steps'] == total['optimizer_steps'] == steps
            and all((target / f'checkpoint-{percent:03d}' / 'checkpoint.json').is_file() for percent in MILESTONES))


def sft(args, env, jobs, config):
    if jobs and not args.dry_run:
        base = (ROOT / 'configs/training/sft.yaml').read_text(encoding='utf-8').rstrip()
        contents = [base, 'other_splits:']
        for split in ('probe', 'dev', 'test'):
            other = args.data / f'{split}.jsonl'
            if not other.is_file():
                raise FileNotFoundError(other)
            contents.append(f'  {split}: {json.dumps(str(other))}')
        atomic_write(config, ('\n'.join(contents) + '\n').encode())
    run_jobs(jobs, env, args.dry_run)


def evaluate_sft(args, gpus, env):
    baseline = args.output / 'mechanism'
    if not args.dry_run:
        for model in MODEL_DIRS:
            for path in (baseline / model / f'{split}.jsonl' for split in ('dev', 'probe', 'test')):
                if not path.is_file():
                    raise FileNotFoundError(path)
            for percent in MILESTONES:
                checkpoint = args.output / 'sft' / model / f'checkpoint-{percent:03d}'
                if not all((checkpoint / file).is_file() for file in ('checkpoint.json', 'budget.json')):
                    raise ValueError(f'{checkpoint}: complete SFT before evaluating')

    for percent in MILESTONES:
        tag = f'checkpoint-{percent:03d}'
        folders = {model: args.output / 'evaluation' / model / tag for model in MODEL_DIRS}
        checkpoints = {model: args.output / 'sft' / model / tag for model in MODEL_DIRS}
        base_test = {model: baseline / model / 'test.jsonl' for model in MODEL_DIRS}
        probe_rows = {model: baseline / model / 'probe.jsonl' if percent == 0 else folders[model] / 'probe.jsonl'
                      for model in MODEL_DIRS}
        test_rows = {model: base_test[model] if percent == 0 else folders[model] / 'test.jsonl' for model in MODEL_DIRS}
        if percent:
            if args.dry_run or not all(path.is_file() for path in probe_rows.values()):
                rollout_batch(args, gpus, env, 'probe', probe_rows, checkpoints)
            if args.dry_run or not all(path.is_file() for path in test_rows.values()):
                rollout_batch(args, gpus, env, 'test', test_rows, checkpoints)

        jobs = []
        for index, (model, folder) in enumerate(folders.items()):
            probe = folder / 'probe.pkl'
            command = (args.python, '-m', 'legal_rl.diagnose', '--checkpoint', checkpoints[model], '--device', 'cuda:0',
                       '--rollouts', probe_rows[model], '--fit-probe', probe.with_suffix('.tmp'),
                       '--output', folder / 'probe-invalid.jsonl', '--prior-data', args.data / 'train.jsonl')
            if args.dry_run or not probe.is_file():
                jobs.append(Job((gpus[2 * index],), command, folder / 'probe.log'))
        run_jobs(jobs, env, args.dry_run)

        comparisons = []
        for model, folder in folders.items():
            probe = folder / 'probe.pkl'
            if not args.dry_run and not probe.is_file():
                probe.with_suffix('.tmp').replace(probe)
            command = (args.python, '-m', 'legal_rl.analyze', 'checkpoint', '--base-dev', baseline / model / 'dev.jsonl',
                       '--base', base_test[model], '--data', test_rows[model], '--milestone', str(percent),
                       '--training-budget', checkpoints[model] / 'budget.json', '--output', folder / 'migration.jsonl')
            comparisons.append(Job((), command, folder / 'migration.log'))
        run_jobs(comparisons, env, args.dry_run)


def record_stage(args, stage):
    if args.dry_run:
        return
    record = dict(stage=stage, milestones=MILESTONES,
                  behavior_status={'C/E/Q': 'reviewed slot interventions required',
                                   'legal_condition_response': 'verified case pairs required',
                                   'irrelevant_perturbation_consistency': 'verified case pairs required'})
    atomic_write(args.output / 'pipeline.json', (json.dumps(record, indent=2) + '\n').encode())


def pipeline(args, gpus, env):
    jobs, config = sft_training_jobs(args, gpus, 'both', args.steps, reuse_complete=True)
    record_stage(args, 'base_measurement')
    measure(args, gpus, env, 'all')
    record_stage(args, 'sft')
    sft(args, env, jobs, config)
    record_stage(args, 'checkpoint_evaluation')
    evaluate_sft(args, gpus, env)
    record_stage(args, 'complete')


def gpu_usage(gpus, *, idle_memory_mib=0):
    def query(option):
        result = subprocess.run(['nvidia-smi', option, '--format=csv,noheader,nounits'],
                                check=True, capture_output=True, text=True, timeout=10)
        return [tuple(field.strip() for field in line.split(',')) for line in result.stdout.splitlines() if line.strip()]

    devices = {}
    for index, uuid, memory, utilization in query('--query-gpu=index,uuid,memory.used,utilization.gpu'):
        devices[index] = devices[uuid] = (uuid, memory, utilization)
    missing = [gpu for gpu in gpus if gpu not in devices]
    if missing or len({devices[gpu][0] for gpu in gpus}) != len(gpus):
        raise RuntimeError(f'Expected four distinct physical GPUs for {gpus}; unknown IDs: {missing}')
    active = {uuid for uuid, _ in query('--query-compute-apps=gpu_uuid,pid')}
    busy = []
    for gpu in gpus:
        uuid, memory, utilization = devices[gpu]
        if int(memory) > idle_memory_mib or int(utilization) or uuid in active:
            busy.append(f'{gpu} ({memory} MiB, {utilization}%)')
    return busy


def wait_for_pipeline(progress, gpus):
    previous = None
    while True:
        try:
            status_data = json.loads(progress.read_text(encoding='utf-8'))
            stage = status_data.get('stage') if isinstance(status_data, dict) else None
        except (OSError, ValueError) as error:
            status = f'waiting for a readable pipeline status at {progress} ({error})'
        else:
            if stage != 'complete':
                status = f'waiting for {progress.parent.name} to finish (stage: {stage})'
            else:
                try:
                    busy = gpu_usage(gpus)
                except (OSError, subprocess.SubprocessError, ValueError) as error:
                    status = f'waiting for a valid GPU status ({error})'
                else:
                    if not busy:
                        print(f'{progress.parent.name} complete and GPUs {", ".join(gpus)} idle. Starting experiment.', flush=True)
                        return
                    status = f'{progress.parent.name} complete; waiting for GPUs {", ".join(busy)}'
        if status != previous:
            print(status, flush=True)
            previous = status
        time.sleep(30)


def handle_term(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', default=os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3')
    parser.add_argument('--models', type=Path, default=Path.home() / 'models')
    parser.add_argument('--python', type=Path, help='Python executable for training and evaluation workers')
    parser.add_argument('--data', type=Path, default=ROOT / 'runs/slja-v1/data')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/slja-qwen')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without starting workers')
    parser.add_argument('--wait-for-pipeline', type=Path, help='Before run, wait for this pipeline.json and idle GPUs')
    subparsers = parser.add_subparsers(dest='action', required=True)
    eval_parser = subparsers.add_parser('measure', help='Measure both base models using two GPUs each')
    eval_parser.add_argument('split', choices=(*SPLITS, 'all'), nargs='?', default='all')
    sft_parser = subparsers.add_parser('sft', help='Run both models on two GPUs each, or one model on four GPUs')
    sft_parser.add_argument('model', choices=(*MODEL_DIRS, 'both'), nargs='?', default='both')
    sft_parser.add_argument('--steps', type=int, help='Override the one-pass optimizer-step count')
    run_parser = subparsers.add_parser('run', help='Measure all base splits, train both models, then evaluate checkpoints')
    run_parser.add_argument('--steps', type=int, help='Override the one-pass optimizer-step count')
    subparsers.add_parser('evaluate-sft', help='Evaluate the saved SFT checkpoints with the existing baselines')
    args = parser.parse_args()
    gpus = tuple(gpu.strip() for gpu in args.gpus.split(','))
    if len(gpus) != 4 or len(set(gpus)) != 4 or not all(gpus):
        parser.error('--gpus requires four distinct device IDs')
    if getattr(args, 'steps', None) is not None and args.steps < 1:
        parser.error('--steps must be positive')
    args.models, args.data, args.output = (path.expanduser().resolve() for path in (args.models, args.data, args.output))
    args.python = (args.python or (args.models / '.venv/bin/python')).expanduser().absolute()
    signal.signal(signal.SIGTERM, handle_term)
    try:
        env = runtime_env()
        if args.action == 'run':
            if args.wait_for_pipeline and not args.dry_run:
                progress = args.wait_for_pipeline.expanduser().resolve()
                if progress == args.output / 'pipeline.json':
                    raise ValueError('The upstream pipeline must use a different output directory')
                wait_for_pipeline(progress, gpus)
            pipeline(args, gpus, env)
        elif args.action == 'evaluate-sft':
            evaluate_sft(args, gpus, env)
            progress = args.output / 'pipeline.json'
            if progress.is_file() and json.loads(progress.read_text()).get('stage') == 'checkpoint_evaluation':
                record_stage(args, 'complete')
        elif args.action == 'measure':
            measure(args, gpus, env, args.split)
        else:
            jobs, config = sft_training_jobs(args, gpus, args.model, args.steps)
            sft(args, env, jobs, config)
    except KeyboardInterrupt:
        parser.exit(130, 'Interrupted. Worker processes stopped.\n')
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()

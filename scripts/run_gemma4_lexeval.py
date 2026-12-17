"""Run the frozen Gemma 4 E4B LexEval SFT, GRPO and checkpoint measurements."""
import argparse
import csv
import fcntl
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import torch
import transformers
from transformers import AutoTokenizer

from legal_rl.common import load_model, parse, prompt, read_jsonl, saved_jsonl_prefix
from legal_rl.models.architectures import Gemma4Adapter, adapter_for
from legal_rl.models.config import checkpoint_source
from legal_rl.post_train import checkpoint_milestones, encode_training_row, grpo_completion_limit, training_config
from legal_rl.process_metrics import ANCHOR
from legal_rl.training_data import load_training_rows
from scripts.run_qwen_dpo import ALIGNMENT_FIELDS
from scripts.run_slja_qwen import ROOT, Job, atomic_write, gpu_usage, handle_term, run_jobs

MODEL = Path.home() / 'models/gemma-4-E4B-it'
PROFILE = ROOT / 'configs/models/gemma4_e4b.yaml'
OUTPUT = ROOT / 'runs/gemma4-e4b-lexeval'
DATA = {
    'grpo': ROOT / 'runs/qwen-grpo/lexeval/data/grpo.jsonl',
    'sft': ROOT / 'runs/lexeval-v1/data/sft_dpo_aligned.jsonl',
    'dev': ROOT / 'runs/section3-archive/runs/lexeval-v1/data/dev.jsonl',
    'test': ROOT / 'runs/section3-archive/runs/lexeval-v1/data/test.jsonl',
}
SHA256 = {
    'grpo': 'bcfe1525118da9bdb1835abaeb2bfe6ede10c88a531685b9e412868d1a7b09f7',
    'sft': 'd7b13ae475ceeaacc110d9c5f6f9aef3e21a99e2f9e97ff9b6ee774e7464222d',
    'dev': '8d05a45b3f5e790ac5e322e915dc10e4e2617f1f2d483b59470e519be54baeb6',
    'test': 'd6673bbeb1c3958bc3ff969d5870ffbe0d52e40fa9c23272fdaa2a1684c7f172',
}
STEPS = 1818
OVERRIDES = {'max_seq_length': 4096, 'max_new_tokens': 512, 'grpo_micro_batch_size': 1}
EVAL_ARGS = ('--mechanism', '--protocol', 'masked', '--eci-start', 'anchored', '--temperature', '0',
             '--max-new-tokens', '512', '--measure-points', '11', '--tau', '1.5', '--seed', '42',
             '--device', 'cuda:0', '--resume')
EVAL_SETTINGS = dict(architecture='Gemma4Adapter', ccr_protocol='CCR-masked', eci_start='anchored',
                     candidate_protocol='fixed-verbalizer-v2', CCR_temperature=1.5, length_norm=False,
                     measure_points=11, rollout_temperature=0, rollout_max_new_tokens=512, rollout_seed=42)


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def validate_inputs():
    for name, path in DATA.items():
        if digest(path) != SHA256[name]:
            raise ValueError(f'{path}: does not match the frozen LexEval input')
    return {split: read_jsonl(DATA[split]) for split in ('dev', 'test')}


def preflight(model):
    held_out = validate_inputs()
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    training = {}
    maxima = {}
    for method in ('grpo', 'sft'):
        config = training_config(ROOT / f'configs/training/{method}.yaml', PROFILE, model=str(model),
                                 steps=STEPS, cap_rollout_to_context=method == 'grpo', **OVERRIDES)
        summary = ROOT / f'qwen35_{method}_experiment_summary/tables/training_runs.csv'
        with summary.open(encoding='utf-8-sig') as handle:
            historical = next(row for row in csv.DictReader(handle)
                              if row['dataset'] == 'LexEval' and row['model'] == 'Qwen3.5-4B')
        fields = ['device', 'mixed_precision', 'gradient_checkpointing', 'steps', 'gradient_accumulation_steps',
                  'learning_rate', 'max_seq_length', 'seed', 'finetune', 'method']
        if method == 'grpo':
            fields.extend(['beta', 'group_size', 'grpo_micro_batch_size', 'max_new_tokens',
                           'temperature', 'format_weight', 'correctness_weight', 'verifier'])
        expected = {**{field: config[field] for field in fields}, 'world_size': 2, 'dataset_rows': 3636,
                    **{f'lora_{field}': value for field, value in config['lora'].items()}}
        if any(str(int(value) if isinstance(value, bool) else value) != historical[key]
               for key, value in expected.items()) or config.get('reference_model') is not None:
            raise ValueError(f'{method}: configuration differs from the frozen historical settings')
        rows, _ = load_training_rows(DATA[method], method, {split: DATA[split] for split in held_out})
        training[method] = rows
        if len(rows) != 3636 or len({row['question_id'] for row in rows}) != len(rows):
            raise ValueError(f'{method}: expected 3636 distinct training questions')
        maxima[method] = {'prompt': 0, 'suffix': 0, 'total': 0}
        context_caps = []
        rejected = []
        for row in rows:
            try:
                _, ids, suffixes = encode_training_row(row, tokenizer, config)
            except ValueError as error:
                rejected.append(str(error))
                continue
            suffix = len(suffixes[0]) if suffixes else grpo_completion_limit(len(ids), config)
            if method == 'grpo' and suffix < config['max_new_tokens']:
                context_caps.append(dict(question_id=row['question_id'], prompt_tokens=len(ids), max_new_tokens=suffix))
            for key, value in (('prompt', len(ids)), ('suffix', suffix), ('total', len(ids) + suffix)):
                maxima[method][key] = max(maxima[method][key], value)
        if rejected:
            raise ValueError(f'{method}: {len(rejected)} rows failed the length check. First failures: {rejected[:5]}')
        if context_caps:
            maxima[method]['context_caps'] = context_caps
    for grpo, sft in zip(training['grpo'], training['sft'], strict=True):
        if (any(grpo[key] != sft[key] for key in ALIGNMENT_FIELDS)
                or parse(sft['response'], sft['labels'])[1] != sft['answer']):
            raise ValueError(f"{sft['question_id']}: frozen training rows differ")
    anchor_tokens = len(tokenizer.encode(ANCHOR, add_special_tokens=False))
    if anchor_tokens < 1 or not tokenizer.chat_template:
        raise ValueError('Gemma tokenizer must support the fixed scoring anchor and native chat template')
    for split, count in (('dev', 500), ('test', 800)):
        rows = held_out[split]
        if (len(rows) != count or len({row['question_id'] for row in rows}) != count
                or any(row['labels'] != list('ABCD') or row['answer'] not in row['labels'] or not row['case_id']
                       for row in rows)):
            raise ValueError(f'{split}: unexpected held-out input schema')
        longest = max(len(tokenizer.encode(prompt(row, tokenizer), add_special_tokens=False)) for row in rows)
        if longest + OVERRIDES['max_new_tokens'] + anchor_tokens > OVERRIDES['max_seq_length']:
            raise ValueError(f'{split}: prompt, generation allowance and anchor exceed 4096 tokens')
        maxima[split] = {'prompt': longest, 'total_with_budget_and_anchor': longest + 512 + anchor_tokens}
    print(json.dumps(dict(train_rows=3636, dev_rows=500, test_rows=800, token_maxima=maxima), indent=2), flush=True)
    return maxima


def verify_adapter(checkpoint, model, device):
    base, lora, *_ = checkpoint_source(checkpoint, str(model), None)
    loaded, tokenizer = load_model(base, lora, device=device)
    adapter = adapter_for(loaded, tokenizer)
    if not isinstance(adapter, Gemma4Adapter):
        raise ValueError('Checkpoint did not load as Gemma4Adapter')
    ids = torch.tensor([[5, 12, 18, 38, 21, 45, 31, 90, 2, 12, 32]], device=loaded.device)
    changed = ids.clone()
    changed[:, 4:6] += 5
    blocked = (4, 6, 'masked')
    full = adapter.answer_logits(ids, 3)
    torch.testing.assert_close(full, adapter.answer_logits(ids, 3, block=(4, 4, 'masked')), rtol=0, atol=0)
    torch.testing.assert_close(adapter.answer_logits(ids, 3, block=blocked),
                               adapter.answer_logits(changed, 3, block=blocked), rtol=0, atol=0)
    if torch.equal(full, adapter.answer_logits(changed, 3)):
        raise ValueError('Changing visible reasoning failed to change Full logits')
    positions = torch.arange(adapter.sliding_window + 3, device=loaded.device)
    _, kwargs = adapter.blocked_inputs(positions[None, :], 4, 6, 'masked')
    masks = kwargs['attention_mask']
    distance = positions[:, None] - positions[None, :]
    full_allowed = masks['full_attention'][0, 0].isfinite()
    for mask in masks.values():
        if mask[..., 6:, 4:6].isfinite().any():
            raise ValueError('An anchor or candidate query still sees blocked reasoning')
    torch.testing.assert_close(masks['sliding_attention'][0, 0].isfinite(),
                               full_allowed & (distance < adapter.sliding_window))
    if not full_allowed[-1, 0]:
        raise ValueError('Global attention must retain distant prompt tokens')
    print(f'Gemma4Adapter verified at {checkpoint or base}: native attention, global and sliding-window masks',
          flush=True)


def train_job(model, output, method, gpus, steps):
    command = [sys.executable, '-m', 'accelerate.commands.launch', '--config_file',
               ROOT / 'configs/training/accelerate_multi.yaml', '--main_process_port', '0', '--module',
               'legal_rl.post_train', '--config', ROOT / f'configs/training/{method}.yaml', '--model-config',
               PROFILE, '--model', model, '--data', DATA[method], '--output', output / method,
               '--steps', str(steps), '--verify-steps', '2']
    for key, value in OVERRIDES.items():
        command.extend([f"--{key.replace('_', '-')}", str(value)])
    if method == 'grpo':
        command.append('--cap-rollout-to-context')
    return Job(gpus, tuple(command), output / f'{method}.log')


def eval_job(output, model, method, milestone, split, gpu, checkpoint=None, limit=None):
    directory = output / 'measurements' / method / f'checkpoint-{milestone:03d}'
    result = directory / f'{split}.jsonl'
    command = (sys.executable, '-m', 'legal_rl.rollouts', '--model-config', PROFILE, '--model', model,
               '--data', DATA[split], '--output', result, *EVAL_ARGS)
    if checkpoint:
        command += ('--checkpoint', checkpoint)
    if limit is not None:
        command += ('--limit', str(limit))
    return Job((gpu,), command, directory / f'{split}.log')


def ready(path, model, milestone, steps=STEPS):
    if not (path / 'checkpoint.json').is_file():
        return False
    _, _, base, _, kind = checkpoint_source(path, str(model), None)
    manifest = json.loads((path / 'checkpoint.json').read_text())
    budget = json.loads((path / 'budget.json').read_text())
    expected_step = checkpoint_milestones(steps)[milestone]
    if (base != str(model) or kind != ('lora' if milestone else 'base')
            or manifest['milestone'] != milestone or manifest['completed_steps'] != expected_step
            or budget['optimizer_steps'] != expected_step or budget['num_train_samples'] != 2 * expected_step
            or not (path / 'tokenizer.json').is_file()
            or (milestone and not all((path / name).stat().st_size > 0
                                     for name in ('adapter_config.json', 'adapter_model.safetensors')))):
        raise ValueError(f'{path}: checkpoint contents or budget differ from the frozen run')
    return True


def evaluate(output, model, tasks, gpus, env):
    pending = []
    items = {}
    for method, milestone, split, checkpoint in tasks:
        result = output / 'measurements' / method / f'checkpoint-{milestone:03d}' / f'{split}.jsonl'
        if split not in items:
            items[split] = read_jsonl(DATA[split])
        settings = dict(model=str(model), checkpoint=str(checkpoint), **EVAL_SETTINGS)
        saved = saved_jsonl_prefix(result, items[split],
                                   ('question_id', 'case_id', 'text', 'labels', 'answer'), settings)
        if len(saved) < len(items[split]):
            pending.append((method, milestone, split, checkpoint))
    for offset in range(0, len(pending), len(gpus)):
        jobs = [eval_job(output, model, method, milestone, split, gpu, checkpoint)
                for (method, milestone, split, checkpoint), gpu in zip(pending[offset:], gpus)]
        run_jobs(jobs, env, dry_run=False)


def checkpoint_tasks(output, model, method, milestones):
    tasks = []
    for milestone in milestones:
        checkpoint = output / method / f'checkpoint-{milestone:03d}'
        if ready(checkpoint, model, milestone):
            tasks.append((method, milestone, 'dev', checkpoint))
            if milestone == 100:
                tasks.append((method, milestone, 'test', checkpoint))
    return tasks


def evaluate_base(output, model, gpus, env):
    checkpoint = output / 'grpo/checkpoint-000'
    if not ready(checkpoint, model, 0):
        raise ValueError('The shared Base checkpoint has not been published')
    evaluate(output, model, [('base', 0, split, checkpoint) for split in ('dev', 'test')], gpus, env)


def smoke_check(output, model, method):
    path = output / method
    config = json.loads((path / 'config.json').read_text())
    expected = training_config(ROOT / f'configs/training/{method}.yaml', PROFILE, model=str(model),
                               data=str(DATA[method]), steps=2, verify_steps=2, **OVERRIDES)
    if method == 'grpo':
        expected['cap_rollout_to_context'] = True
    expected.update(world_size=2, dataset_rows=3636)
    if any(config.get(name) != value for name, value in expected.items()):
        raise ValueError(f'{path}: smoke training configuration differs from the frozen run')
    for milestone in (0, 25, 50, 100):
        if not ready(path / f'checkpoint-{milestone:03d}', model, milestone, steps=2):
            raise ValueError(f'{path}: missing smoke checkpoint {milestone}')
    rows = [row for rank in range(2) for row in read_jsonl(path / f'train-rank{rank}.jsonl')]
    if (len(rows) != 4 or not all(math.isfinite(row['loss']) and math.isfinite(row['grad_norm']) for row in rows)
            or not any(row['grad_norm'] > 0 for row in rows)):
        raise ValueError(f'{path}: smoke training did not produce two finite optimizer updates with gradients')
    if method == 'grpo':
        if (any(len(row['rewards']) != 8 or not all(math.isfinite(reward) for reward in row['rewards'])
                for row in rows) or all(row['same_reward_group'] for row in rows)):
            raise ValueError(f'{path}: smoke GRPO rewards never distinguished sampled responses')
    budget = json.loads((path / 'budget.json').read_text())
    seconds = budget['gpu_wall_time_sec']
    peak = budget['peak_vram_gb']
    if not seconds or not peak:
        raise ValueError(f'{path}: missing GPU measurements')
    print(f'{method} smoke: peak allocated {peak:.2f} GiB, two steps {seconds:.1f}s, '
          f'rough {STEPS}-step estimate {seconds * STEPS / 7200:.1f} h', flush=True)


def check_smoke_rollouts(stage, model):
    rows = saved_jsonl_prefix(stage / 'measurements/base/checkpoint-000/dev.jsonl', read_jsonl(DATA['dev'])[:32],
                              ('question_id', 'case_id', 'text', 'labels', 'answer'),
                              dict(model=str(model), **EVAL_SETTINGS))
    if (len(rows) != 32 or any(len(row['p0']) != 4 for row in rows)
            or not any(row['prediction'] is not None for row in rows)
            or not any(row['ccr_status'] == 'ok' for row in rows)):
        raise ValueError('The 32-question preflight did not produce usable anchored measurements')
    for row in rows:
        if row['ccr_status'] == 'ok':
            first, last = row['CCR_curve'][0], row['CCR_curve'][-1]
            if (first['t'] != 0 or first['d'] != 0 or first['p_full'] != first['p_blocked']
                    or first['p_full'] != row['p0'] or last['p_full'] != row['p_end']
                    or last['t'] != row['reasoning_tokens'] or len(row['sampled_token_positions']) != 11):
                raise ValueError(f"{row['question_id']}: anchored ECI and CCR disagree")
    print(f"32-question smoke: {sum(r['label_legal'] for r in rows)} legal labels, "
          f"{sum(r['format_valid'] for r in rows)} valid formats, "
          f"{sum(r['ccr_status'] == 'ok' for r in rows)} usable curves", flush=True)


def smoke(output, model, grpo_gpus, sft_gpus, env):
    stage = output / 'smoke'
    run_jobs([eval_job(stage, model, 'base', 0, 'dev', grpo_gpus[0], limit=32)], env, dry_run=False)
    check_smoke_rollouts(stage, model)
    grpo = train_job(model, stage, 'grpo', grpo_gpus, 2)
    sft = train_job(model, stage, 'sft', sft_gpus, 2)
    if grpo_gpus == sft_gpus:
        run_jobs([grpo], env, dry_run=False)
        run_jobs([sft], env, dry_run=False)
    else:
        run_jobs([grpo, sft], env, dry_run=False)
    for method in ('grpo', 'sft'):
        smoke_check(stage, model, method)
    checkpoint = stage / 'sft/checkpoint-100'
    command = (sys.executable, '-m', 'scripts.run_gemma4_lexeval', 'verify-adapter',
               '--model', model, '--checkpoint', checkpoint)
    run_jobs([Job((sft_gpus[0],), command, stage / 'verify-adapter.log')], env, dry_run=False)


def start_training(job, env):
    gpus = ','.join(job.gpus)
    print(f'CUDA_VISIBLE_DEVICES={gpus} {shlex.join(map(str, job.command))} >> {job.log} 2>&1', flush=True)
    with job.log.open('ab') as log:
        return subprocess.Popen(job.command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env={**env, 'CUDA_VISIBLE_DEVICES': gpus}, start_new_session=True)


def wait_training(process, job, output, method):
    log_path = output / method / 'train-rank0.jsonl'
    observed = set()
    while True:
        if len(observed) < 2 and log_path.is_file():
            # Per-rank log lines are flushed as soon as each update is recorded.
            for line in log_path.read_text().splitlines(keepends=True)[:2]:
                if not line.endswith('\n'):
                    continue
                row = json.loads(line)
                step = row['target_step']
                if step not in observed:
                    print(f"{method} step {step}: loss {row['loss']:.6g}, grad norm {row['grad_norm']:.6g}, "
                          f"{row['step_wall_sec']:.1f}s", flush=True)
                    observed.add(step)
        status = process.poll()
        if status is not None:
            if status:
                raise RuntimeError(f'{method} exited with status {status}. See {job.log}')
            return
        if len(observed) >= 2:
            return
        time.sleep(5)


def completed(process, job):
    status = process.wait()
    if status:
        raise RuntimeError(f'Training exited with status {status}. See {job.log}')


def run(output, model, gpus, env, verified_smoke=None):
    if any((output / name).exists() for name in ('provenance.json', 'smoke', 'sft', 'grpo', 'measurements')):
        raise ValueError(f'{output}: use measure to resume evaluation or a fresh output for training')
    grpo_gpus, sft_gpus = gpus[:2], gpus[-2:]
    maxima = preflight(model)
    provenance = dict(model=str(model), upstream_model='google/gemma-4-E4B-it', upstream_revision='master',
                      model_sha256={name: digest(model / name) for name in ('model.safetensors', 'config.json',
                                                                          'tokenizer.json', 'chat_template.jinja',
                                                                          'generation_config.json')},
                      inputs={name: {'path': str(DATA[name]), 'sha256': value} for name, value in SHA256.items()},
                      code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                      code_diff_sha256=sha256(subprocess.check_output(
                          ['git', 'diff', 'HEAD', '--', 'legal_rl', 'configs', 'scripts'])).hexdigest(),
                      frozen_plan_sha256=digest(ROOT / 'real_plan.md'),
                      launcher_sha256=digest(Path(__file__)), transformers=transformers.__version__,
                      torch=torch.__version__, grpo_gpus=grpo_gpus, sft_gpus=sft_gpus, token_maxima=maxima,
                      use_hub_kernels=env['USE_HUB_KERNELS'],
                      verified_smoke=str(verified_smoke) if verified_smoke else None)
    if verified_smoke:
        check_smoke_rollouts(verified_smoke, model)
        for method in ('grpo', 'sft'):
            smoke_check(verified_smoke, model, method)
        adapter_log = (verified_smoke / 'verify-adapter.log').read_text()
        if 'Gemma4Adapter verified at' not in adapter_log:
            raise ValueError('The independent smoke check has no successful LoRA adapter verification')
    atomic_write(output / 'provenance.json', (json.dumps(provenance, indent=2) + '\n').encode())
    print(f'GRPO GPUs {grpo_gpus}, SFT GPUs {sft_gpus}, output {output}', flush=True)
    if not verified_smoke:
        smoke(output, model, grpo_gpus, sft_gpus, env)
    grpo_job = train_job(model, output, 'grpo', grpo_gpus, STEPS)
    sft_job = train_job(model, output, 'sft', sft_gpus, STEPS)
    active = []
    try:
        grpo = start_training(grpo_job, env)
        active.append(grpo)
        if grpo_gpus == sft_gpus:
            wait_training(grpo, grpo_job, output, 'grpo')
            completed(grpo, grpo_job)
        sft = start_training(sft_job, env)
        active.append(sft)
        try:
            wait_training(sft, sft_job, output, 'sft')
            if grpo_gpus != sft_gpus:
                wait_training(grpo, grpo_job, output, 'grpo')
            completed(sft, sft_job)
            evaluate_base(output, model, sft_gpus, env)
            sft_tasks = checkpoint_tasks(output, model, 'sft', (25, 50, 100))
            if len(sft_tasks) != 4:
                raise ValueError('SFT exited without publishing every required checkpoint')
            evaluate(output, model, sft_tasks, sft_gpus, env)
            pending = [25, 50, 100]
            while pending:
                tasks = checkpoint_tasks(output, model, 'grpo', pending)
                evaluate(output, model, tasks, sft_gpus, env)
                measured = {milestone for _, milestone, _, _ in tasks}
                pending = [milestone for milestone in pending if milestone not in measured]
                if pending:
                    if grpo.poll() is not None:
                        completed(grpo, grpo_job)
                        raise ValueError(f'GRPO exited without publishing checkpoints {pending}')
                    time.sleep(30)
        except Exception:
            print('SFT or evaluation failed. GRPO will continue to its training endpoint.', flush=True)
            completed(grpo, grpo_job)
            raise
        completed(grpo, grpo_job)
    finally:
        for process in active:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=15)
    print(f'Training and checkpoint measurements complete: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('check', 'run', 'measure', 'verify-adapter'))
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--verified-smoke', type=Path, help='Reuse the verified independent smoke run')
    args = parser.parse_args()
    model, output = args.model.resolve(), args.output.resolve()
    if args.stage == 'check':
        preflight(model)
        return
    if args.stage == 'verify-adapter':
        verify_adapter(args.checkpoint, model, os.environ.get('GEMMA_VERIFY_DEVICE', 'cuda:0'))
        return
    if not output.is_relative_to(ROOT / 'runs') or not output.name.startswith('gemma4-e4b-lexeval'):
        parser.error('--output must be a Gemma-specific directory under runs/')
    os.chdir(ROOT)
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'HF_HUB_OFFLINE': '1',
           'USE_HUB_KERNELS': 'NO', 'OMP_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false',
           'PYTHONUNBUFFERED': '1'}
    signal.signal(signal.SIGTERM, handle_term)
    with (output / '.launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpus = tuple(gpu for gpu in ('0', '1', '2', '3') if not gpu_usage((gpu,), idle_memory_mib=128))
        if args.stage == 'run':
            if len(gpus) < 2:
                raise RuntimeError('At least two idle GPUs are required')
            verified = args.verified_smoke.resolve() if args.verified_smoke else None
            run(output, model, gpus if len(gpus) == 4 else gpus[:2], env, verified)
        else:
            validate_inputs()
            if not gpus:
                raise RuntimeError('At least one idle GPU is required for measurement')
            evaluate_base(output, model, gpus, env)
            for method in ('sft', 'grpo'):
                tasks = checkpoint_tasks(output, model, method, (25, 50, 100))
                evaluate(output, model, tasks, gpus, env)


if __name__ == '__main__':
    main()

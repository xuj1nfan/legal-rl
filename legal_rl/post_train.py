"""Run SFT, DPO, or on-policy GRPO with PEFT and Accelerate."""
import argparse
from contextlib import nullcontext
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import tempfile
from time import perf_counter

from accelerate import Accelerator
from accelerate.utils import AutocastKwargs, set_seed
from peft import LoraConfig, get_peft_model
import torch
import torch.nn.functional as F

from .budget import BudgetTracker
from .common import load_model, render_prompt, target_logprobs
from .models.config import read_config
from .sampling import sampled_tokens
from .training_data import load_training_rows

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'training' / 'common.yaml'


def checkpoint_milestones(steps):
    return {percent: math.ceil(steps * percent / 100) for percent in (0, 25, 50, 100)}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def grpo_completion_limit(prompt_tokens, config):
    limit = config['max_new_tokens']
    if config.get('cap_rollout_to_context'):
        return min(limit, config['max_seq_length'] - prompt_tokens)
    return limit


def save_milestone(accelerator, model, tokenizer, output, config, percent, step, budget):
    counts = budget.export()
    if accelerator.is_main_process:
        target = output / f'checkpoint-{percent:03d}'
        kind = 'base' if percent == 0 else config['finetune']
        with tempfile.TemporaryDirectory(prefix=f'.{target.name}-', dir=output) as staging:
            staging = Path(staging)
            if kind != 'base':
                accelerator.unwrap_model(model).save_pretrained(staging, safe_serialization=True)
            tokenizer.save_pretrained(staging)
            write_json(staging / 'budget.json', counts)
            write_json(staging / 'checkpoint.json', dict(kind=kind, base_model=config['model'],
                                                       milestone=percent, completed_steps=step))
            staging.rename(target)
    accelerator.wait_for_everyone()


def encode_training_row(row, tokenizer, config):
    prefix = render_prompt(row['prompt'], tokenizer)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    prompt_ids = encode(prefix)
    method = config['method']
    keys = {'sft': ('response',), 'dpo': ('chosen', 'rejected'), 'grpo': ()}[method]
    suffixes = [encode(row[key]) for key in keys]
    if keys and (tokenizer.eos_token_id is None or any(not ids for ids in suffixes)):
        raise ValueError(f"{row['sample_id']}: missing completion tokens or tokenizer EOS")
    for ids in suffixes:
        if ids[-1] != tokenizer.eos_token_id:
            ids.append(tokenizer.eos_token_id)
    limit = max(map(len, suffixes)) if suffixes else grpo_completion_limit(len(prompt_ids), config)
    if not prompt_ids or limit < 1 or len(prompt_ids) + limit > config['max_seq_length']:
        raise ValueError(f"{row['sample_id']}: prompt plus completion exceeds max_seq_length or is empty")
    return prefix, prompt_ids, suffixes


def batch_for(prompt_ids, suffixes, pad, device):
    length = max(map(len, suffixes))
    count = len(suffixes)
    prefix = torch.as_tensor(prompt_ids, device=device)
    suffix = torch.full((count, length), pad, dtype=torch.long, device=device)
    active = torch.arange(length, device=device)[None, :] < torch.tensor(
        [len(ids) for ids in suffixes], device=device)[:, None]
    for i, ids in enumerate(suffixes):
        suffix[i, :len(ids)] = torch.as_tensor(ids, device=device)
    inputs = torch.cat((prefix.expand(count, -1), suffix), dim=1)
    attention = torch.cat((torch.ones((count, len(prefix)), dtype=torch.bool, device=device), active), dim=1)
    queries = torch.arange(len(prefix) - 1, inputs.shape[1] - 1, device=device)
    return dict(input_ids=inputs, attention_mask=attention, use_cache=False), queries, suffix, active


def token_scores(model, batch, supports_slice, temperature=1.0):
    inputs, queries, targets, active = batch
    logits = (model(**inputs, logits_to_keep=queries).logits if supports_slice
              else model(**inputs).logits.index_select(1, queries))
    return target_logprobs(logits.float() / temperature, targets).masked_fill(~active, 0)


def group_advantages(rewards):
    # Equal rewards become exact zeros before the reductions.
    shifted = rewards - rewards[0]
    return (shifted - shifted.mean()) / (shifted.std(unbiased=False) + 1e-6)


def training_order(size, weights, seed):
    rng = random.Random(seed)
    indices = list(range(size))
    while True:
        if weights is None:
            rng.shuffle(indices)
            yield from indices
        else:
            yield from rng.choices(indices, weights=weights, k=size)


def verifier_from_config(path):
    module, name = path.split(':', 1)
    return getattr(importlib.import_module(module), name)()


def reference_scores(model, reference, batch, supports_slice, temperature):
    with torch.no_grad():
        if reference is not None:
            base = reference
            context = nullcontext()
        else:
            base = model
            context = model.disable_adapter()
        with context:
            return token_scores(base, batch, supports_slice, temperature)


def check_reference_tokenizer(tokenizer, reference_tokenizer):
    if (tokenizer.get_vocab() != reference_tokenizer.get_vocab()
            or tokenizer.eos_token_id != reference_tokenizer.eos_token_id):
        raise ValueError('The reference must use the same token vocabulary and EOS ID')


def sample_group(model, tokenizer, prefix, config, micro_batch_size, max_new_tokens=None):
    # Generate with the evaluation graph and keep the optimization graph in
    # training mode so decoder activation checkpointing works during backward.
    was_training = model.training
    model.eval()
    try:
        completions = []
        for start in range(0, config['group_size'], micro_batch_size):
            count = min(micro_batch_size, config['group_size'] - start)
            prompt_ids, samples = sampled_tokens(model, tokenizer, prefix, count,
                                                 max_new_tokens or config['max_new_tokens'], config['temperature'])
            completions.extend(samples)
    finally:
        model.train(was_training)
    return prompt_ids[0], completions


def check_and_backward(accelerator, loss):
    finite_ranks = accelerator.reduce(torch.isfinite(loss).int(), reduction='sum').item()
    if finite_ranks != accelerator.num_processes:
        raise FloatingPointError('Nonfinite loss reached the training loop')
    accelerator.backward(loss)
    return float(loss.detach())


def train_example(model, raw, reference, tok, row, encoded, config, supports_slice, verifier, accelerator):
    method = config['method']
    prefix, prompt_ids, suffixes = encoded
    beta = config.get('beta', 0)
    log = {'sample_id': row['sample_id'], 'task_type': row['task_type']}
    if method != 'grpo':
        batch = batch_for(prompt_ids, suffixes, tok.pad_token_id, raw.device)
        current = token_scores(model, batch, supports_slice)
        count = int(batch[-1].sum().item())
        if method == 'sft':
            loss = -current.sum() / count
        else:
            policy = current.sum(dim=1)
            baseline = reference_scores(raw, reference, batch, supports_slice, 1.0).sum(dim=1)
            loss = -F.logsigmoid(beta * ((policy[0] - policy[1]) - (baseline[0] - baseline[1])))
        return check_and_backward(accelerator, loss), 0, count, log

    group_size = config['group_size']
    micro_batch_size = min(group_size, config.get('grpo_micro_batch_size', group_size))
    completion_limit = grpo_completion_limit(len(prompt_ids), config)
    prompt_ids, suffixes = sample_group(raw, tok, prefix, config, micro_batch_size, completion_limit)
    outputs = tok.batch_decode(suffixes, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    verified = [verifier(text, row) for text in outputs]
    rewards = torch.tensor([config['format_weight'] * item.format_reward
                            + config['correctness_weight'] * item.correctness_reward
                            for item in verified], device=raw.device)
    advantages = group_advantages(rewards)
    legal = [item.legal for item in verified]
    strict = [item.legal and bool(item.format_reward) for item in verified]
    eos = raw.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    truncated = sum(len(ids) == completion_limit and int(ids[-1]) not in eos for ids in suffixes)
    log.update(rewards=rewards.tolist(), reward_mean=float(rewards.mean()),
               reward_std=float(rewards.std(unbiased=False)), legal_ratio=sum(legal) / group_size,
               valid_ratio=sum(strict) / group_size, format_rewards=[item.format_reward for item in verified],
               correctness_rewards=[item.correctness_reward for item in verified],
               advantages=advantages.tolist(), grpo_micro_batch_size=micro_batch_size,
               max_new_tokens_used=completion_limit,
               same_reward_group=bool((rewards == rewards[0]).all()), truncated_rollouts=truncated)
    count = sum(map(len, suffixes))
    temperature = config['temperature']
    loss_value = 0.0
    for start in range(0, group_size, micro_batch_size):
        stop = min(start + micro_batch_size, group_size)
        batch = batch_for(prompt_ids, suffixes[start:stop], tok.pad_token_id, raw.device)
        # Only the final chunk needs to reduce the accumulated gradients.
        sync = accelerator.no_sync(model) if stop < group_size else nullcontext()
        with sync:
            with torch.no_grad():
                old = token_scores(raw, batch, supports_slice, temperature)
            ref = reference_scores(raw, reference, batch, supports_slice, temperature) if beta else None
            current = token_scores(model, batch, supports_slice, temperature)
            token_loss = -(current - old).exp() * advantages[start:stop, None]
            if ref is not None:
                delta = ref - current
                token_loss = token_loss + beta * (delta.expm1() - delta)
            active = batch[-1]
            # Normalize by the original group size, independent of the split.
            loss = (token_loss.masked_fill(~active, 0).sum(1) / active.sum(1)).sum() / group_size
            loss_value += check_and_backward(accelerator, loss)
    return loss_value, count, count, log


def run(config):
    method = config['method']
    steps = config['steps']
    accumulation = config['gradient_accumulation_steps']
    if (method not in ('sft', 'dpo', 'grpo') or config['finetune'] not in ('full', 'lora')
            or min(steps, accumulation, config['max_seq_length']) < 1
            or not math.isfinite(config['learning_rate']) or config['learning_rate'] <= 0):
        raise ValueError('Invalid training configuration')
    if method == 'dpo' and (not math.isfinite(config['beta']) or config['beta'] <= 0):
        raise ValueError('DPO beta must be positive and finite')
    if method == 'grpo' and (config['group_size'] < 2 or config['max_new_tokens'] < 1
                             or type(config.get('grpo_micro_batch_size', 1)) is not int
                             or config.get('grpo_micro_batch_size', 1) < 1
                             or not math.isfinite(config['temperature']) or config['temperature'] <= 0
                             or any(not math.isfinite(config[k]) or config[k] < 0
                                    for k in ('beta', 'format_weight', 'correctness_weight'))):
        raise ValueError('Invalid GRPO configuration')
    if config['device'] == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA training requires an available CUDA device')
    if config['device'] == 'cpu' and config['mixed_precision'] == 'fp16':
        raise ValueError('CPU execution does not support fp16 training')
    rows, weights = load_training_rows(config['data'], method, config.get('other_splits', {}),
                                       config.get('quadrants'), config.get('quadrant_weights'))
    verifier = verifier_from_config(config['verifier']) if method == 'grpo' else None
    # Preference and rollout training mix gradient-free reference scores with
    # the policy forward. Reusing their cached casts can change the autograd
    # graph between the forward and activation-checkpoint recomputation.
    autocast = [AutocastKwargs(cache_enabled=False)] if method != 'sft' else None
    a = Accelerator(cpu=config['device'] == 'cpu', mixed_precision=config['mixed_precision'],
                    gradient_accumulation_steps=accumulation, kwargs_handlers=autocast)
    output = Path(config['output'])
    occupied = int(output.exists() and any(output.iterdir()))
    if a.reduce(torch.tensor(occupied, device=a.device), reduction='sum').item():
        raise ValueError('Training output directory must be empty')
    if a.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'config.json', {**config, 'world_size': a.num_processes, 'dataset_rows': len(rows)})
    a.wait_for_everyone()
    set_seed(config['seed'])
    dtype = {'no': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[config['mixed_precision']]
    # Accelerate applies fp16 autocast and scaling to float32 trainable weights.
    weight_dtype = dtype if dtype != torch.float16 or config['finetune'] == 'lora' else torch.float32
    raw, tok = load_model(config['model'], train=True, device=a.device, dtype=weight_dtype,
                          attn_implementation='sdpa')
    supports_slice = 'logits_to_keep' in inspect.signature(raw.forward).parameters
    if config['finetune'] == 'lora':
        raw = get_peft_model(raw, LoraConfig(task_type='CAUSAL_LM', **config['lora']))
    raw.config.use_cache = False
    if config['gradient_checkpointing']:
        raw.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if method != 'sft':
        # Preference and policy scores require deterministic likelihoods.
        # Keep the training flag enabled so the policy uses checkpointing.
        for module in raw.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
            if hasattr(module, 'attention_dropout'):
                module.attention_dropout = 0.0
    reference = None
    if method != 'sft' and config['beta'] and (config.get('reference_model') or config['finetune'] == 'full'):
        reference, ref_tok = load_model(config.get('reference_model') or config['model'],
                                        device=a.device, dtype=dtype, attn_implementation='sdpa')
        check_reference_tokenizer(tok, ref_tok)
        reference.requires_grad_(False)
        if supports_slice and 'logits_to_keep' not in inspect.signature(reference.forward).parameters:
            raise ValueError('Reference model must support the same logits interface')
    encoded = [encode_training_row(row, tok, config) for row in rows]
    optimizer = torch.optim.AdamW((param for param in raw.parameters() if param.requires_grad),
                                  lr=config['learning_rate'])
    model, optimizer = a.prepare(raw, optimizer)
    set_seed(config['seed'], device_specific=True)
    order = training_order(len(rows), weights, config['seed'])
    budget = BudgetTracker(a)
    save_milestone(a, model, tok, output, config, 0, 0, budget)
    milestones = checkpoint_milestones(steps)
    with (output / f'train-rank{a.process_index}.jsonl').open('w', encoding='utf-8', buffering=1) as log:
        completed = 0
        while completed < steps:
            started = perf_counter()
            for _ in range(accumulation):
                index = [next(order) for _ in range(a.num_processes)][a.process_index]
                with a.accumulate(model), a.autocast():
                    loss, generated, optimized, entry = train_example(
                        model, raw, reference, tok, rows[index], encoded[index], config, supports_slice,
                        verifier, a)
                    if a.sync_gradients and config.get('verify_steps', 0) > completed:
                        norms = [p.grad.detach().float().norm() for p in raw.parameters() if p.grad is not None]
                        norm = torch.stack(norms).norm() if norms else torch.zeros((), device=a.device)
                        finite_ranks = a.reduce(torch.isfinite(norm).int(), reduction='sum').item()
                        if finite_ranks != a.num_processes:
                            raise FloatingPointError('Nonfinite gradient reached the optimizer')
                        entry['grad_norm'] = float(norm)
                    optimizer.step()
                    optimizer.zero_grad()
                budget.record(generated, optimized, entry.get('same_reward_group'),
                              entry.get('truncated_rollouts', 0), config.get('group_size', 0))
                log.write(json.dumps({**entry, 'loss': loss, 'generated_tokens': generated,
                                      'optimized_tokens': optimized, 'target_step': completed + 1,
                                      'step_wall_sec': perf_counter() - started},
                                     ensure_ascii=False) + '\n')
            if a.optimizer_step_was_skipped:
                log.write(json.dumps({'target_step': completed + 1, 'optimizer_step_skipped': True}) + '\n')
                continue
            completed += 1
            budget.steps = completed
            for percent, step in milestones.items():
                if step == completed:
                    save_milestone(a, model, tok, output, config, percent, step, budget)
    totals = budget.export()
    if a.is_main_process:
        write_json(output / 'budget.json', totals)
        print(json.dumps(totals), flush=True)
    a.wait_for_everyone()


def training_config(config_path, model_config=None, **overrides):
    shared = read_config(DEFAULT_CONFIG)
    chosen = read_config(config_path)
    profile = read_config(model_config) if model_config else {}
    preset = dict(profile.get('training', {}))
    grpo = preset.pop('grpo', {})
    if chosen['method'] == 'grpo':
        preset.update(grpo)
    config = {**shared, **chosen, **({'model': profile['model']} if 'model' in profile else {}),
              **preset, **overrides}
    config['lora'] = {**shared['lora'], **chosen.get('lora', {}), **preset.get('lora', {})}
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--model-config', help='Model YAML with optional training defaults')
    parser.add_argument('--model')
    parser.add_argument('--data')
    parser.add_argument('--output')
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    parser.add_argument('--mixed-precision', choices=('no', 'bf16', 'fp16'))
    parser.add_argument('--steps', type=int)
    parser.add_argument('--grpo-micro-batch-size', type=int)
    parser.add_argument('--max-new-tokens', type=int)
    parser.add_argument('--max-seq-length', type=int)
    parser.add_argument('--cap-rollout-to-context', action='store_true', default=None,
                        help='Allow GRPO to use a smaller generation budget for long prompts')
    parser.add_argument('--verify-steps', type=int, help='Check and log gradient norms for this many initial steps')
    parser.add_argument('--finetune', choices=('lora', 'full'))
    args = parser.parse_args()
    cli = {k: v for k, v in vars(args).items() if k not in ('config', 'model_config') and v is not None}
    config = training_config(args.config, args.model_config, **cli)
    for required in ('model', 'data', 'output'):
        if not config.get(required):
            parser.error(f'Supply --{required} or set {required} in the YAML')
    local = Path(config['model']).expanduser()
    if local.exists():
        config['model'] = str(local.resolve())
    run(config)


if __name__ == '__main__':
    main()

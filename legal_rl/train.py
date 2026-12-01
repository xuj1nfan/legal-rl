import argparse
import json
from pathlib import Path
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tqdm import trange
from .common import *
from .sampling import sampled_tokens, token_logprob
from .mechanism import METHODS, GROUPS, DEFAULT_WEIGHTS, sampling_weight, fixed_prefix


def sequence_logprob(model, tok, prefix, completion):
    pre = tok.encode(prefix, add_special_tokens=False)
    suffix = tok.encode(completion, add_special_tokens=False)
    if not suffix:
        return None
    ids = torch.tensor([pre + suffix], device=model.device)
    logits = model(ids).logits[0, len(pre)-1:-1].float()
    targets = torch.tensor(suffix, device=model.device)
    return F.log_softmax(logits, -1).gather(1, targets[:, None]).squeeze(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True); p.add_argument('--data', required=True); p.add_argument('--output', required=True)
    p.add_argument('--steps', type=int, default=100); p.add_argument('--group-size', type=int, default=4)
    p.add_argument('--max-new-tokens', type=int, default=256); p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--lr', type=float, default=1e-5); p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--epochs-per-group', type=int, default=1); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--method', choices=METHODS, default='standard')
    p.add_argument('--branch', action='store_true', help='Compatibility alias for --method map')
    p.add_argument('--device', default='cpu')
    p.add_argument('--allow-unstructured-reward', action='store_true', help='Disable default structural reward gate (explicit ablation only)')
    p.add_argument('--token-budget', type=int, help='Hard cap on sampled suffix tokens; excludes prior diagnostic cost')
    p.add_argument('--update-budget', type=int, help='Hard cap on optimizer updates')
    for group in GROUPS:
        p.add_argument('--weight-' + group.replace('_', '-'), type=float, default=DEFAULT_WEIGHTS[group])
    a = p.parse_args(); seed_all(a.seed)
    if a.temperature <= 0 or a.group_size < 2: p.error('temperature must be positive and group-size at least 2')
    if a.steps < 1 or a.max_new_tokens < 1 or a.epochs_per_group < 1: p.error('Budgets and epochs must be positive')
    if a.token_budget is not None and a.token_budget < a.group_size: p.error('Token budget must permit at least one token per branch')
    if a.update_budget is not None and a.update_budget < 1: p.error('Update budget must be positive')
    if a.branch:
        if a.method != 'standard': p.error('Use either --branch or --method')
        a.method = 'map'
    rows = read_jsonl(a.data)
    if not rows or len({r['id'] for r in rows}) != len(rows): p.error('Training requires exactly one original question/seed per ID')
    if any(r.get('offline_intervention') or 'flipped_completion' in r for r in rows):
        p.error('Offline intervention artifacts cannot be used as training input; use original prepared diagnostics')
    weights = {g: getattr(a, 'weight_' + g) for g in GROUPS}
    if any(w < 0 or not np.isfinite(w) for w in weights.values()): p.error('Quadrant weights must be finite and nonnegative')
    try:
        sampling_weights = [sampling_weight(r, a.method, weights) for r in rows]
        for row, weight in zip(rows, sampling_weights):
            if weight > 0: fixed_prefix(row, a.method)
    except (ValueError, KeyError) as error: p.error(str(error))
    if any(not np.isfinite(w) for w in sampling_weights): p.error('Sampling weights must be finite')
    if not any(sampling_weights): p.error('No eligible questions for the requested method')
    if str(a.device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(torch.device(a.device))
    model, tok = load_model(a.model, train=True, device=a.device)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                              target_modules='all-linear', task_type='CAUSAL_LM'))
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    with open(Path(a.output) / 'config.json', 'w') as f: json.dump(vars(a), f, indent=2)
    total_tokens = updates = groups = 0
    with open(Path(a.output) / 'train.jsonl', 'w', encoding='utf-8') as log:
        for step in trange(a.steps):
            if a.update_budget is not None and updates >= a.update_budget: break
            max_tokens = a.max_new_tokens
            if a.token_budget is not None:
                max_tokens = min(max_tokens, (a.token_budget-total_tokens)//a.group_size)
                if max_tokens < 1: break
            row = random.choices(rows, weights=sampling_weights, k=1)[0]
            fixed = fixed_prefix(row, a.method)
            prefix = prompt(row, tok) + fixed
            model.eval()
            prefix_ids, samples = sampled_tokens(model, tok, prefix, a.group_size, max_tokens, a.temperature)
            completions = [tok.decode(ids, skip_special_tokens=True) for ids in samples]
            format_valid = [validate_structure(fixed + c) for c in completions]
            rewards = [float((valid or a.allow_unstructured_reward) and parse(fixed + c, row['labels'])[1] == row['answer'])
                       for c, valid in zip(completions, format_valid)]
            advantages = (np.array(rewards) - np.mean(rewards)) / (np.std(rewards) + 1e-6)
            generated = sum(len(ids) for ids in samples)
            total_tokens += generated; groups += 1
            with torch.no_grad():
                old = [token_logprob(model, prefix_ids, ids, a.temperature).detach() for ids in samples] if np.any(advantages) else []
            # Keep generation and likelihood evaluation in the same deterministic model mode.
            model.eval(); loss_value = 0.0
            epochs = a.epochs_per_group if np.any(advantages) else 0
            if a.update_budget is not None: epochs = min(epochs, a.update_budget-updates)
            for _ in range(epochs):
                optimizer.zero_grad()
                for ids, advantage, old_lp in zip(samples, advantages, old):
                    if not len(ids): continue
                    current = token_logprob(model, prefix_ids, ids, a.temperature)
                    ratio = (current - old_lp).exp()
                    adv = torch.tensor(advantage, device=model.device, dtype=current.dtype)
                    loss = -torch.minimum(ratio * adv, ratio.clamp(1-a.clip, 1+a.clip) * adv).mean() / a.group_size
                    loss.backward(); loss_value += loss.item()
                optimizer.step(); updates += 1
            log.write(json.dumps({'step': step, 'id': row['id'], 'rewards': rewards,
                                  'success_rate': float(np.mean(rewards)), 'loss': loss_value,
                                  'format_valid_rate': float(np.mean(format_valid)),
                                  'method': a.method, 'group': row.get('group'), 'branched': bool(fixed),
                                  'zero_variance': not bool(np.any(advantages)), 'optimizer_updates': updates,
                                  'generated_tokens': generated, 'total_generated_tokens': total_tokens}) + '\n')
            log.flush()
    with open(Path(a.output) / 'summary.json', 'w') as f:
        json.dump(dict(method=a.method, sampled_groups=groups, optimizer_updates=updates,
                       generated_tokens=total_tokens, diagnostic_cost_included=False,
                       peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(torch.device(a.device)) if str(a.device).startswith('cuda') else None), f, indent=2)
    model.save_pretrained(a.output); tok.save_pretrained(a.output)


if __name__ == '__main__': main()

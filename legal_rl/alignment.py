"""Question-level teacher-forced LoRA gradient alignment (a LearnAlign proxy)."""
import argparse
from collections import defaultdict
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from .common import *
from .train import sequence_logprob
from .splits import question_id, validate_disjoint


def gradient(model, tok, row, params):
    model.zero_grad(set_to_none=True)
    lp = sequence_logprob(model, tok, prompt(row, tok), row['completion'])
    if lp is None: return None
    (-lp.mean()).backward()
    return torch.cat([p.grad.detach().float().flatten().cpu() if p.grad is not None else torch.zeros(p.numel()) for p in params])


def question_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get('offline_intervention') or 'flipped_completion' in row:
            raise ValueError('Offline intervention artifacts cannot be used for alignment preparation')
        groups[question_id(row)].append(row)
    for question, samples in groups.items():
        for field in ('task', 'text', 'labels', 'answer'):
            if any(r.get(field) != samples[0].get(field) for r in samples):
                raise ValueError(f'{question}: inconsistent question field {field}')
    return groups


def mean_correct_gradient(model, tok, samples, params):
    total, count = None, 0
    for row in samples:
        if row.get('correct') is not True: continue
        g = gradient(model, tok, row, params)
        if g is not None:
            total = g.clone() if total is None else total + g
            count += 1
    return (total/count if count else None), count


def align_questions(model, tok, rows, validation):
    params = [p for p in model.parameters() if p.requires_grad]
    # Each validation question contributes once, regardless of its rollout count.
    reference, count = None, 0
    for samples in tqdm(question_groups(validation).values(), desc='validation questions'):
        g, _ = mean_correct_gradient(model, tok, samples, params)
        if g is not None:
            reference = g.clone() if reference is None else reference + g
            count += 1
    if not count: raise ValueError('Validation set has no usable correct rollout for reference gradient')
    reference /= count
    out = []
    for samples in tqdm(question_groups(rows).values(), desc='training questions'):
        g, usable = mean_correct_gradient(model, tok, samples, params)
        correct_count = sum(r.get('correct') is True for r in samples)
        status = 'ok' if g is not None else ('no_correct_rollout' if not correct_count else 'empty_correct_rollout')
        alignment = float(torch.nn.functional.cosine_similarity(g[None], reference[None])) if g is not None else None
        # Retain the first ORIGINAL seed as representative, never a counterfactual.
        out.append({**samples[0], 'alignment': alignment, 'alignment_status': status,
                    'alignment_correct_rollouts': usable, 'alignment_total_rollouts': len(samples)})
    model.zero_grad(set_to_none=True)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--adapter')
    p.add_argument('--data', required=True); p.add_argument('--validation', required=True); p.add_argument('--output', required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    train, dev = read_jsonl(a.data), read_jsonl(a.validation)
    validate_disjoint({'train': train, 'dev': dev})
    model, tok = load_model(a.model, a.adapter, train=True, device=a.device)
    if not a.adapter:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules='all-linear', task_type='CAUSAL_LM'))
    model.eval()
    write_jsonl(a.output, align_questions(model, tok, train, dev))


if __name__ == '__main__': main()

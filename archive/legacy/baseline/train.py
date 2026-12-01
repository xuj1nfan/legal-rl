"""Plain on-policy GRPO for the discrete LawBench subset."""
import argparse
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from tqdm import trange
from legal_rl.common import load_model, read_jsonl, seed_all
from legal_rl.sampling import sampled_tokens, token_logprob
from .data import parse


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='/data/xujinfan/models/qwen3-4b-instruct')
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--group-size', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--beta', type=float, default=0.04, help='Reference-policy KL coefficient; 0 disables KL')
    p.add_argument('--epochs-per-group', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.group_size < 2 or min(a.steps, a.max_new_tokens, a.epochs_per_group) < 1 or a.temperature <= 0 or a.beta < 0 or not 0 <= a.clip < 1: p.error('invalid training parameters')
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    if world > 1:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        a.device = f'cuda:{local_rank}'
        dist.init_process_group(backend='nccl')
    rows = read_jsonl(a.data)
    if not rows or len({r['id'] for r in rows}) != len(rows): p.error('data must contain unique question IDs')
    out = Path(a.output)
    if rank == 0:
        if out.exists() and any(out.iterdir()): p.error('output directory must be empty')
        out.mkdir(parents=True, exist_ok=True)
        (out/'config.json').write_text(json.dumps({**vars(a), 'world_size': world}, indent=2), encoding='utf-8')
    if world > 1: dist.barrier(device_ids=[local_rank])
    seed_all(a.seed)

    model, tok = load_model(a.model, train=True, device=a.device, attn_implementation="sdpa")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0, target_modules='all-linear', task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    if world > 1:
        for param in model.parameters():
            if param.requires_grad: dist.broadcast(param.data, src=0)
    seed_all(a.seed + rank)
    optim = torch.optim.AdamW(model.parameters(), lr=a.lr)
    updates = tokens = 0
    log_path = out / ('train.jsonl' if world == 1 else f'train-rank{rank}.jsonl')
    with log_path.open('w', encoding='utf-8') as log:
        for step in trange(a.steps, disable=rank != 0):
            row = random.choice(rows)
            prefix = tok.apply_chat_template([{'role':'user', 'content':row['prompt']}], tokenize=False, add_generation_prompt=True) if tok.chat_template else row['prompt']+'\n'
            model.eval()
            prefix_ids, samples = sampled_tokens(model, tok, prefix, a.group_size, a.max_new_tokens, a.temperature)
            texts = [tok.decode(x, skip_special_tokens=True) for x in samples]
            predictions = [parse(x, row['labels']) for x in texts]
            rewards = np.array([float(x == row['answer']) for x in predictions])
            adv = (rewards-rewards.mean())/(rewards.std(ddof=1)+1e-4)
            tokens += sum(len(x) for x in samples)
            with torch.no_grad():
                old = [token_logprob(model, prefix_ids, x, a.temperature).detach() for x in samples]
                if a.beta:
                    with model.disable_adapter():
                        ref = [token_logprob(model, prefix_ids, x, a.temperature).detach() for x in samples]
                else: ref = [None]*len(samples)
            loss_value = 0.0
            for _ in range(a.epochs_per_group):
                optim.zero_grad()
                for ids, advantage, old_lp, ref_lp in zip(samples, adv, old, ref):
                    current = token_logprob(model, prefix_ids, ids, a.temperature)
                    ratio = (current-old_lp).exp()
                    objective = torch.minimum(ratio*advantage, ratio.clamp(1-a.clip, 1+a.clip)*advantage)
                    kl = (ref_lp-current).exp()-(ref_lp-current)-1 if ref_lp is not None else 0
                    loss = (-objective+a.beta*kl).mean()/a.group_size
                    loss.backward()
                    loss_value += loss.item()
                if world > 1:
                    for param in model.parameters():
                        if param.requires_grad:
                            if param.grad is None: param.grad = torch.zeros_like(param)
                            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                            param.grad.div_(world)
                optim.step(); updates += 1
            log.write(json.dumps(dict(step=step, id=row['id'], rewards=rewards.tolist(), predictions=predictions, completions=texts, loss=loss_value, generated_tokens=tokens), ensure_ascii=False)+'\n'); log.flush()
    if world > 1:
        total_tokens = torch.tensor(tokens, device=a.device, dtype=torch.long)
        dist.all_reduce(total_tokens)
        tokens = total_tokens.item()
    if rank == 0:
        model.save_pretrained(out); tok.save_pretrained(out)
        (out/'summary.json').write_text(json.dumps(dict(groups=a.steps * world, updates=updates, generated_tokens=tokens, world_size=world), indent=2), encoding='utf-8')
    if world > 1: dist.destroy_process_group()

if __name__ == '__main__': main()

"""Check exact blocked-logit isolation with a configured local or Hub model."""
import argparse
import json
from pathlib import Path

import torch

from legal_rl.common import load_model, prompt
from legal_rl.models.architectures import adapter_for
from legal_rl.models.config import read_config


def check(adapter, trials):
    tokenizer, model = adapter.tokenizer, adapter.model
    device = model.device
    rendered = prompt({
        'task': 'legal_mcqa',
        'text': '虚构规则规定登记人才可查看记录。甲已登记。\nA. 可查看\nB. 禁止查看\nC. 自动删除\nD. 转交',
        'labels': list('ABCD'),
    }, tokenizer)
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
    reasoning = tokenizer.encode(
        '[事实要素] yes: 甲已经登记。\n[规范匹配] yes: 满足查看条件。\n[例外/抗辩审查] no: 无例外。\n',
        add_special_tokens=False)
    candidate_prefix = tokenizer.encode(' A B C', add_special_tokens=False)
    if not prompt_ids or not reasoning or len(candidate_prefix) < 2:
        raise ValueError('Isolation fixture requires nonempty prompt and reasoning, and multiple candidate tokens')

    protocol = adapter.default_protocol
    start, end = len(prompt_ids), len(prompt_ids) + len(reasoning)
    ids = torch.tensor([prompt_ids + reasoning + adapter.anchor_ids + candidate_prefix], device=device)
    # Query at the last anchor and at every token in the teacher-forced prefix.
    count = 1 + len(candidate_prefix)
    block = (start, end, protocol)
    blocked = adapter.answer_logits(ids, count, block=block)
    full = adapter.answer_logits(ids, count)
    generator = torch.Generator().manual_seed(86)
    token_pool = min(len(tokenizer), model.config.get_text_config().vocab_size, 4096)
    blocked_error, full_change = 0.0, 0.0
    for _ in range(trials):
        changed = ids.clone()
        changed[:, start:end] = torch.randint(2, token_pool, (1, end - start), generator=generator).to(device)
        blocked_error = max(blocked_error, (blocked - adapter.answer_logits(changed, count, block=block)).abs().max().item())
        full_change = max(full_change, (full - adapter.answer_logits(changed, count)).abs().max().item())

    changed = ids.clone()
    changed[:, :start] = torch.randint(2, token_pool, (1, start), generator=generator).to(device)
    prompt_change = (blocked - adapter.answer_logits(changed, count, block=block)).abs().max().item()
    return {
        **adapter.pathway_metadata(protocol),
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'dtype': str(model.dtype),
        'pytorch_version': torch.__version__,
        'prompt_tokens': start,
        'reasoning_tokens': end - start,
        'query_count': count,
        'perturbations': trials,
        'blocked_reasoning_logit_max_abs_error': blocked_error,
        'full_reasoning_logit_max_abs_change': full_change,
        'blocked_prompt_logit_max_abs_change': prompt_change,
        'passed': blocked_error == 0.0 and full_change > 0.0 and prompt_change > 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model')
    parser.add_argument('--model-config')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--perturbations', type=int, default=5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = read_config(args.model_config) if args.model_config else {}
    source = args.model or config.get('model')
    if source is None or args.perturbations < 1:
        parser.error('Supply a model and at least one perturbation')
    model, tokenizer = load_model(source, device=args.device)
    adapter = adapter_for(model, tokenizer)
    if config.get('protocol', adapter.default_protocol) != adapter.default_protocol:
        parser.error('Configured protocol differs from the tested model graph')
    result = {'model': source, **check(adapter, args.perturbations)}
    report = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as handle:
            handle.write(report + '\n')
    print(report)
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

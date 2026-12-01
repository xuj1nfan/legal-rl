"""Greedy evaluation of the baseline adapter on a held-out JSONL split."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import torch
from legal_rl.common import load_model, read_jsonl
from .data import parse


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='/data/xujinfan/models/qwen3-4b-instruct')
    p.add_argument('--adapter')
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--max-new-tokens', type=int, default=256)
    a = p.parse_args()
    rows = read_jsonl(a.data)
    if not rows or a.max_new_tokens < 1: p.error('data must be nonempty and max-new-tokens positive')
    model, tok = load_model(a.model, adapter=a.adapter, device=a.device)
    stats = defaultdict(lambda: [0, 0, 0])
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8') as f:
        for row in rows:
            prefix = tok.apply_chat_template([{'role':'user', 'content':row['prompt']}], tokenize=False, add_generation_prompt=True) if tok.chat_template else row['prompt']+'\n'
            inputs = tok(prefix, return_tensors='pt', add_special_tokens=False).to(model.device)
            with torch.no_grad():
                result = model.generate(**inputs, do_sample=False, max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id)
            text = tok.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            pred = parse(text, row['labels']); correct = pred == row['answer']
            s = stats[row['task']]; s[0] += 1; s[1] += int(correct); s[2] += int(pred is None)
            f.write(json.dumps(dict(id=row['id'], task=row['task'], answer=row['answer'], completion=text, prediction=pred, correct=correct), ensure_ascii=False)+'\n')
    summary = {k: dict(count=n, accuracy=c/n, unparseable=u) for k,(n,c,u) in stats.items()}
    n = sum(x[0] for x in stats.values()); summary['overall'] = dict(count=n, accuracy=sum(x[1] for x in stats.values())/n, unparseable=sum(x[2] for x in stats.values()))
    Path(str(out)+'.summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))

if __name__ == '__main__': main()

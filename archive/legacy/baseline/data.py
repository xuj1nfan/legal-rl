"""Prepare the five discrete-label LawBench tasks supported by probe."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

TASKS = ('1-2', '2-2', '2-4', '2-8', '3-6')


def load(root):
    cases, skipped = [], Counter()
    for task in TASKS:
        path = root / f'{task}.json'
        for i, row in enumerate(json.loads(path.read_text(encoding='utf-8'))):
            if task in ('2-2', '2-4'):
                match = re.search(r'类别包括[：:](.*?)。', row['instruction'])
                if not match:
                    skipped[task] += 1
                    continue
                labels = match.group(1).split('、')
                answer = re.sub(r'^争议焦点类别[：:]|[。\s]+$', '', row['answer'])
            else:
                labels = list('ABCDE' if task == '2-8' else 'ABCD')
                match = re.search(r'(?:正确答案\s*[：:]\s*|\[正确答案\]\s*)([A-E])', row['answer'], re.I)
                answer = match.group(1).upper() if match else None
            if answer not in labels:
                skipped[task] += 1
                continue
            cases.append(dict(id=f'lawbench/{task}/{i}', task=task, prompt=row['instruction']+'\n'+row['question'], answer=answer, labels=labels))
    return cases, skipped


def parse(text, labels):
    text = text.strip()
    if all(len(x) == 1 and x in 'ABCDE' for x in labels):
        m = re.fullmatch(r'(?:\[正确答案\]\s*)?([A-E])\s*(?:<eoa>)?[。.]?', text, re.I)
        result = m.group(1).upper() if m else None
        return result if result in labels else None
    text = re.sub(r'^\[(?:争议焦点|类别)\]\s*', '', text)
    text = re.sub(r'\s*<eoa>\s*$', '', text)
    text = re.sub(r'^[\s"\']+|[\s"\'.。]+$', '', text)
    return next ( (x for x in labels if text.casefold() == x.casefold()), None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=Path('/data/xujinfan/datasets/LawBench/LawBench-repo/data/zero_shot'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--test-fraction', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if not 0 < a.test_fraction < 1: p.error('test-fraction must be between 0 and 1')
    rows, skipped = load(a.source)
    if not rows: p.error('no supported rows')
    a.output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for task in TASKS:
        group = [r for r in rows if r['task'] == task]
        random.Random(f'{a.seed}:{task}').shuffle(group)
        n = max(1, int(len(group)*a.test_fraction)) if len(group) > 1 else 0
        counts[task] = {'train': len(group)-n, 'test': n}
        for split, subset in [('train', group[n:]), ('test', group[:n])]:
            mode = 'w' if task == TASKS[0] else 'a'
            with (a.output / f'{split}.jsonl').open(mode, encoding='utf-8') as f:
                for row in subset: f.write(json.dumps(row, ensure_ascii=False)+'\n')
    hashes = {t: hashlib.sha256((a.source/f'{t}.json').read_bytes()).hexdigest() for t in TASKS}
    (a.output/'manifest.json').write_text(json.dumps(dict(seed=a.seed, test_fraction=a.test_fraction, counts=counts, skipped=skipped, source_sha256=hashes), ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(counts, ensure_ascii=False))

if __name__ == '__main__': main()

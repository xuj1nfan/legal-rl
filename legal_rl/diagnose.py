"""Disjoint per-task/node probes, layer selection, ECI and causal attention ablation."""
import argparse
import pickle
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm
from .common import *
from .mechanism import early_commitment, pivotal_slot

NODES = ('start',) + SLOTS
PROBE_VERSION = 2


def node_prefixes(p, completion):
    # T ends before the FIRST final marker token; no marker or answer enters a probe.
    parts = re.split(r'\[final\]', completion, maxsplit=1, flags=re.I)
    if len(parts) != 2:
        raise ValueError('Missing final marker')
    reasoning = parts[0]
    result = {'start': p}
    previous = 0
    for slot in SLOTS:
        match = re.search(rf'\[{slot}\]\s*(yes|no|unknown)\s*[:：][^\r\n]*(?:\r?\n|$)', reasoning, re.I)
        if match is None or match.start() < previous:
            raise ValueError('Missing or unordered structured slot')
        result[slot] = p + reasoning[:match.end()]
        previous = match.end()
    result[SLOTS[-1]] = p + reasoning
    return result


@torch.no_grad()
def hidden(model, tok, text):
    ids = tok(text, return_tensors='pt', add_special_tokens=False).to(model.device)
    states = model(**ids, output_hidden_states=True, use_cache=False).hidden_states
    return np.stack([h[0, -1].float().cpu().numpy() for h in states[1:]])


def reasoning_mask(length, prompt_length, reasoning_end, dtype, device):
    mask = torch.full((length, length), torch.finfo(dtype).min, dtype=dtype, device=device)
    mask = torch.triu(mask, diagonal=1)
    mask[reasoning_end:, prompt_length:reasoning_end] = torch.finfo(dtype).min
    return mask[None, None]


@torch.no_grad()
def ccr(model, tok, p, completion, labels=None):
    # Compare full vocabulary distributions at teacher-forced conclusion positions.
    before, answer = re.split(r'\[final\]', completion, maxsplit=1, flags=re.I)
    prompt_ids = tok.encode(p, add_special_tokens=False)
    reasoning = tok.encode(before, add_special_tokens=False)
    marker = tok.encode('[final]', add_special_tokens=False)
    answer_ids = tok.encode(answer.splitlines()[0], add_special_tokens=False)
    if not answer_ids:
        raise ValueError('Empty conclusion')
    prefix = prompt_ids + reasoning + marker
    ids = torch.tensor([prefix + answer_ids], device=model.device)
    start = len(prefix)-1
    full = model(ids, use_cache=False).logits[0, start:-1].float().log_softmax(-1)
    mask = reasoning_mask(ids.shape[1], len(prompt_ids), len(prompt_ids)+len(reasoning), model.dtype, model.device)
    blocked = model(ids, attention_mask=mask, use_cache=False).logits[0, start:-1].float().log_softmax(-1)
    return max(0.0, float((full.exp() * (full-blocked)).sum(-1).mean().cpu()))


def fit_probes(rows, vectors, seed=42, validation_fraction=0.25, prior_rows=None):
    if not rows: raise ValueError('No valid probe trajectories')
    bundle = dict(version=PROBE_VERSION, fit_ids=sorted({r['id'] for r in rows}), tasks={})
    for task in sorted({r['task'] for r in rows}):
        indices = [i for i, r in enumerate(rows) if r['task'] == task]
        labels = rows[indices[0]]['labels']
        if any(rows[i]['labels'] != labels for i in indices): raise ValueError(f'{task}: inconsistent label schema')
        y = np.array([rows[i]['prediction'] for i in indices])
        groups = [rows[i]['id'] for i in indices]
        # Group split keeps all trajectories of a question on the same side.
        split = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed)
        train, valid = next(split.split(indices, y, groups))
        if set(y[train]) != set(labels) or set(y[valid]) != set(labels):
            raise ValueError(f'{task}: layer train/validation splits must each cover all labels; supply more probe questions')
        features = {node: np.stack([vectors[i][node] for i in indices]) for node in NODES}
        accuracies = []
        for layer in range(features[NODES[-1]].shape[1]):
            probe = LogisticRegression(C=1.0, max_iter=1000).fit(features[NODES[-1]][train, layer], y[train])
            accuracies.append(float(probe.score(features[NODES[-1]][valid, layer], y[valid])))
        layer = int(np.argmax(accuracies))
        probes = {n: LogisticRegression(C=1.0, max_iter=1000).fit(features[n][:, layer], y) for n in NODES}
        if prior_rows is None:
            priors = {label: 1/len(labels) for label in labels}
        else:
            source = {r['id']: r for r in prior_rows if r['task'] == task}
            if not source:
                raise ValueError(f'Missing training prior data for {task}')
            priors = {label: sum(r['answer'] == label for r in source.values())/len(source) for label in labels}
        bundle['tasks'][task] = dict(layer=layer, layer_validation_accuracy=accuracies,
                                    labels=labels, priors=priors, probes=probes)
    return bundle


def diagnose_row(row, vec, task, ccr_value, target='exception', epsilon=0.1):
    predicted, gold = row['prediction'], row['answer']
    confidence, gold_confidence = {}, {}
    for node in NODES:
        probe = task['probes'][node]
        probabilities = probe.predict_proba(vec[node][task['layer']][None])[0]
        confidence[node] = float(probabilities[list(probe.classes_).index(predicted)])
        gold_confidence[node] = float(probabilities[list(probe.classes_).index(gold)])
    slot, jumps, fallback = pivotal_slot(gold_confidence, target)
    baseline = task['priors'][predicted]
    return {**row, 'diagnostic_status': 'ok', 'probe_layer': task['layer']+1,
            'probe_confidence': confidence, 'gold_confidence': gold_confidence,
            'baseline_probability': baseline, 'ECI': early_commitment(confidence['start'], confidence[NODES[-1]], baseline, epsilon),
            'CCR': ccr_value, 'bottleneck': slot, 'slot_jumps': jumps, 'bottleneck_fallback': fallback}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True); p.add_argument('--adapter'); p.add_argument('--device', default='cpu')
    p.add_argument('--rollouts', required=True); p.add_argument('--output', required=True)
    p.add_argument('--fit-probe'); p.add_argument('--probe'); p.add_argument('--prior-data', help='Training questions for long-tail class priors; otherwise uniform')
    p.add_argument('--seed', type=int, default=42); p.add_argument('--validation-fraction', type=float, default=.25)
    p.add_argument('--target-slot', choices=SLOTS, default='exception'); p.add_argument('--epsilon', type=float, default=.1)
    a = p.parse_args()
    if bool(a.fit_probe) == bool(a.probe): p.error('Specify exactly one of --fit-probe or --probe')
    rows = read_jsonl(a.rollouts)
    bundle = None
    if a.probe:
        with open(a.probe, 'rb') as f: bundle = pickle.load(f)
        if bundle.get('version') != PROBE_VERSION: p.error('Legacy probes must be refitted for newplan.md')
        if set(bundle['fit_ids']) & {r['id'] for r in rows}: p.error('Probe fitting/evaluation question IDs overlap')
    model, tok = load_model(a.model, a.adapter, device=a.device)
    vectors, valid_rows, out = [], [], []
    for row in tqdm(rows):
        try:
            nodes = node_prefixes(prompt(row, tok), row['completion'])
            if row.get('prediction') not in row['labels']: raise ValueError('Invalid prediction')
        except ValueError as error:
            out.append({**row, 'diagnostic_status': str(error)}); continue
        vectors.append({n: hidden(model, tok, text) for n, text in nodes.items()}); valid_rows.append(row)
    if a.fit_probe:
        bundle = fit_probes(valid_rows, vectors, a.seed, a.validation_fraction,
                            read_jsonl(a.prior_data) if a.prior_data else None)
        bundle['model'] = a.model; bundle['adapter'] = a.adapter
        Path(a.fit_probe).parent.mkdir(parents=True, exist_ok=True)
        with open(a.fit_probe, 'wb') as f: pickle.dump(bundle, f)
    else:
        if (bundle['model'], bundle['adapter']) != (a.model, a.adapter): p.error('Probe/model checkpoint mismatch')
        for row, vec in tqdm(list(zip(valid_rows, vectors))):
            task = bundle['tasks'].get(row['task'])
            if task is None or task['labels'] != row['labels']:
                out.append({**row, 'diagnostic_status': 'missing_or_incompatible_task_probe'}); continue
            out.append(diagnose_row(row, vec, task, ccr(model, tok, prompt(row, tok), row['completion']), a.target_slot, a.epsilon))
    write_jsonl(a.output, out)


if __name__ == '__main__': main()

"""Disjoint per-task/node probes, layer selection, ECI and causal attention ablation."""
import argparse
import pickle
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from tqdm import tqdm
from .common import *
from .mechanism import early_commitment, pivotal_slot

NODES = ('start',) + SLOTS
PROBE_VERSION = 2


def node_prefixes(p, completion):
    spans = structured_slots(completion)
    return {'start': p, **{slot: p + completion[:spans[slot]] for slot in SLOTS}}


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
    before, marker_and_sep, answer = final_parts(completion)
    answer_char = len(p) + len(before) + len(marker_and_sep)
    full_text = p + before + marker_and_sep + answer
    tokens, boundaries = tokenized_boundaries(tok, full_text, {
        'prompt': len(p), 'reasoning': len(p)+len(before), 'answer': answer_char})
    prompt_end = boundaries['prompt'][0]
    reasoning_end = boundaries['reasoning'][1]
    answer_start = boundaries['answer'][0]
    # Any token straddling prompt/reasoning or reasoning/marker is conservatively
    # counted as reasoning. Refuse ambiguous cases with no marker query left.
    if not 0 <= prompt_end <= reasoning_end <= answer_start-1 < len(tokens)-1:
        raise ValueError('Cannot isolate prompt, reasoning, marker and answer token boundaries')
    ids = torch.tensor([tokens], device=model.device)
    full = model(ids, use_cache=False).logits[0, answer_start-1:-1].float().log_softmax(-1)
    mask = reasoning_mask(len(tokens), prompt_end, reasoning_end, model.dtype, model.device)
    blocked = model(ids, attention_mask=mask, use_cache=False).logits[0, answer_start-1:-1].float().log_softmax(-1)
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
        # Select a deterministic group-disjoint split maximizing class coverage;
        # only outer-training rows enter this search or layer selection.
        split = GroupShuffleSplit(n_splits=128, test_size=validation_fraction, random_state=seed)
        best = None
        try:
            for train_candidate, valid_candidate in split.split(indices, y, groups):
                train_classes = set(y[train_candidate]); valid_classes = set(y[valid_candidate])
                if len(train_classes) < 2 or len(valid_candidate) == 0: continue
                score = (len(train_classes & valid_classes), len(train_classes), len(valid_classes))
                if best is None or score > best[0]: best = (score, train_candidate, valid_candidate)
        except ValueError as error:
            raise ValueError(f'{task}: unable to create group-disjoint layer split: {error}') from error
        if best is None:
            raise ValueError(f'{task}: layer training split needs at least two observed classes and a nonempty validation split')
        _, train, valid = best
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
        observed = sorted(set(y))
        missing = [label for label in labels if label not in observed]
        bundle['tasks'][task] = dict(observed_labels=observed, missing_labels=missing, layer=layer, layer_validation_accuracy=accuracies,
                                    labels=labels, priors=priors, probes=probes)
    return bundle


def diagnose_row(row, vec, task, ccr_value, target='exception', epsilon=0.1):
    predicted, gold = row['prediction'], row['answer']
    confidence, gold_confidence = {}, {}
    for node in NODES:
        probe = task['probes'][node]
        probabilities = probe.predict_proba(vec[node][task['layer']][None])[0]
        classes = list(probe.classes_)
        confidence[node] = float(probabilities[classes.index(predicted)]) if predicted in classes else 0.0
        gold_confidence[node] = float(probabilities[classes.index(gold)]) if gold in classes else 0.0
    slot, jumps, fallback = pivotal_slot(gold_confidence, target)
    baseline = task['priors'][predicted]
    return {**row, 'diagnostic_status': 'ok', 'probe_layer': task['layer']+1,
            'probe_confidence': confidence, 'gold_confidence': gold_confidence,
            'probe_unseen_predicted': predicted not in task['probes'][NODES[0]].classes_,
            'probe_unseen_gold': gold not in task['probes'][NODES[0]].classes_,
            'observed_labels': task.get('observed_labels', list(task['probes'][NODES[0]].classes_)),
            'missing_labels': task.get('missing_labels', []),
            'baseline_probability': baseline, 'ECI': early_commitment(confidence['start'], confidence[NODES[-1]], baseline, epsilon),
            'CCR': ccr_value, 'bottleneck': slot, 'slot_jumps': jumps, 'bottleneck_fallback': fallback}


def oof_diagnose(rows, vectors, model, tok, folds, seed=42, validation_fraction=.25,
                 prior_rows=None, target='exception', epsilon=.1):
    """Outer GroupKFold; every layer selection and fit stays inside its train fold."""
    if folds < 2: raise ValueError('oof-folds must be at least 2')
    out = [None] * len(rows)
    for task in sorted({r['task'] for r in rows}):
        indices = np.array([i for i, r in enumerate(rows) if r['task'] == task])
        groups = [rows[i]['id'] for i in indices]
        if len(set(groups)) < folds:
            raise ValueError(f'{task}: oof-folds={folds} exceeds {len(set(groups))} question groups')
        for fold, (train, valid) in enumerate(GroupKFold(n_splits=folds).split(indices, groups=groups)):
            training = [rows[i] for i in indices[train]]
            validation_ids = {rows[i]['id'] for i in indices[valid]}
            assert not validation_ids & {r['id'] for r in training}
            try:
                bundle = fit_probes(training, [vectors[i] for i in indices[train]], seed,
                                    validation_fraction, prior_rows)
            except ValueError as error:
                raise ValueError(f'{task}: OOF fold {fold}: {error}') from error
            probe = bundle['tasks'][task]
            for i in indices[valid]:
                row = rows[i]
                out[i] = {**diagnose_row(row, vectors[i], probe,
                           ccr(model, tok, prompt(row, tok), row['completion']), target, epsilon),
                          'oof_fold': fold}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True); p.add_argument('--adapter'); p.add_argument('--device', default='cpu')
    p.add_argument('--rollouts', required=True); p.add_argument('--output', required=True)
    p.add_argument('--fit-probe'); p.add_argument('--probe'); p.add_argument('--oof-folds', type=int)
    p.add_argument('--prior-data', help='Training questions for long-tail class priors; otherwise uniform')
    p.add_argument('--seed', type=int, default=42); p.add_argument('--validation-fraction', type=float, default=.25)
    p.add_argument('--target-slot', choices=SLOTS, default='exception'); p.add_argument('--epsilon', type=float, default=.1)
    a = p.parse_args()
    if a.oof_folds is not None:
        if a.oof_folds < 2 or a.probe: p.error('OOF requires K >= 2 and cannot use --probe')
    elif bool(a.fit_probe) == bool(a.probe):
        p.error('Specify exactly one of --fit-probe or --probe, or use --oof-folds')
    rows = read_jsonl(a.rollouts)
    bundle = None
    if a.probe:
        with open(a.probe, 'rb') as f: bundle = pickle.load(f)
        if bundle.get('version') != PROBE_VERSION: p.error('Legacy probes must be refitted for newplan.md')
        if set(bundle['fit_ids']) & {r['id'] for r in rows}: p.error('Probe fitting/evaluation question IDs overlap')
        if (bundle['model'], bundle['adapter']) != (a.model, a.adapter): p.error('Probe/model checkpoint mismatch')
    model, tok = load_model(a.model, a.adapter, device=a.device)
    vectors, valid_rows, valid_indices = [], [], []
    out = [None] * len(rows)
    for index, row in enumerate(tqdm(rows)):
        try:
            nodes = node_prefixes(prompt(row, tok), row['completion'])
            if row.get('prediction') not in row['labels']: raise ValueError('Invalid prediction')
        except ValueError as error:
            out[index] = {**row, 'diagnostic_status': str(error)}
            if a.oof_folds is not None: out[index]['oof_fold'] = None
            continue
        vectors.append({n: hidden(model, tok, text) for n, text in nodes.items()})
        valid_rows.append(row); valid_indices.append(index)
    priors = read_jsonl(a.prior_data) if a.prior_data else None
    if a.oof_folds is not None:
        try:
            diagnosed = oof_diagnose(valid_rows, vectors, model, tok, a.oof_folds, a.seed,
                                     a.validation_fraction, priors, a.target_slot, a.epsilon)
        except ValueError as error: p.error(str(error))
        for index, row in zip(valid_indices, diagnosed): out[index] = row
    elif a.probe:
        for index, row, vec in zip(valid_indices, valid_rows, vectors):
            task = bundle['tasks'].get(row['task'])
            if task is None or task['labels'] != row['labels']:
                out[index] = {**row, 'diagnostic_status': 'missing_or_incompatible_task_probe'}
                continue
            out[index] = diagnose_row(row, vec, task, ccr(model, tok, prompt(row, tok), row['completion']), a.target_slot, a.epsilon)
    if a.fit_probe:
        try:
            bundle = fit_probes(valid_rows, vectors, a.seed, a.validation_fraction, priors)
        except ValueError as error: p.error(str(error))
        bundle['model'] = a.model; bundle['adapter'] = a.adapter
        Path(a.fit_probe).parent.mkdir(parents=True, exist_ok=True)
        with open(a.fit_probe, 'wb') as f: pickle.dump(bundle, f)
    write_jsonl(a.output, [r for r in out if r is not None])


if __name__ == '__main__': main()

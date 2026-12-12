"""Question-disjoint per-task probes and bottleneck selection."""
import argparse
import pickle
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from tqdm import tqdm
from .common import *
from .mechanism import pivotal_slot
from .models.config import checkpoint_source
from .splits import question_id, question_keys, validate_disjoint, with_case_ids

NODES = ('start',) + SLOTS
PROBE_VERSION = 3


class EndpointBoundaryError(ValueError):
    """The historical endpoint's character boundaries cannot be scored."""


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


def ccr_endpoint_legacy(model, tok, p, completion):
    """Historical endpoint-only full-vocabulary KL, averaged over answer tokens."""
    full, blocked = endpoint_logits(model, tok, p, completion)
    log_p, log_q = full.log_softmax(-1), blocked.log_softmax(-1)
    return max(0.0, float((log_p.exp() * (log_p - log_q)).sum(-1).mean().cpu()))


@torch.no_grad()
def endpoint_logits(model, tok, p, completion):
    # Compare distributions at teacher-forced conclusion positions.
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
        raise EndpointBoundaryError('Cannot isolate prompt, reasoning, marker and answer token boundaries')
    ids = torch.tensor([tokens], device=model.device)
    full = model(ids, use_cache=False).logits[0, answer_start-1:-1].float()
    mask = reasoning_mask(len(tokens), prompt_end, reasoning_end, model.dtype, model.device)
    blocked = model(ids, attention_mask=mask, use_cache=False).logits[0, answer_start-1:-1].float()
    return full, blocked


def layer_selection_split(y, groups, task, seed=42, validation_fraction=0.25):
    # Only outer-training rows enter the group-disjoint class coverage search.
    split = GroupShuffleSplit(n_splits=128, test_size=validation_fraction, random_state=seed)
    best = None
    try:
        for train, valid in split.split(y, y, groups):
            train_classes = set(y[train])
            valid_classes = set(y[valid])
            if len(train_classes) < 2 or len(valid) == 0:
                continue
            score = (len(train_classes & valid_classes), len(train_classes), len(valid_classes))
            if best is None or score > best[0]:
                best = score, train, valid
    except ValueError as error:
        raise ValueError(f'{task}: unable to create group-disjoint layer split: {error}') from error
    if best is None:
        raise ValueError(f'{task}: layer training split needs at least two observed classes and a nonempty validation split')
    _, train, valid = best
    return train, valid


def fit_probes(rows, vectors, seed=42, validation_fraction=0.25, prior_rows=None):
    if not rows: raise ValueError('No valid probe trajectories')
    rows = with_case_ids(rows)
    bundle = dict(version=PROBE_VERSION, fit_ids=sorted({key for r in rows for key in question_keys(r)}), tasks={})
    for task in sorted({r['task'] for r in rows}):
        indices = [i for i, r in enumerate(rows) if r['task'] == task]
        labels = rows[indices[0]]['labels']
        if any(rows[i]['labels'] != labels for i in indices): raise ValueError(f'{task}: inconsistent label schema')
        y = np.array([rows[i]['prediction'] for i in indices])
        groups = [question_id(rows[i]) for i in indices]
        train, valid = layer_selection_split(y, groups, task, seed, validation_fraction)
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
            source = {r.get('question_id') or r['id']: r for r in prior_rows
                      if (r.get('task') or r.get('task_type')) == task}
            if not source:
                raise ValueError(f'Missing training prior data for {task}')
            priors = {label: sum(r['answer'] == label for r in source.values())/len(source) for label in labels}
        observed = sorted(set(y))
        missing = [label for label in labels if label not in observed]
        bundle['tasks'][task] = dict(observed_labels=observed, missing_labels=missing, layer=layer, layer_validation_accuracy=accuracies,
                                    labels=labels, priors=priors, probes=probes)
    return bundle


def diagnose_row(row, vec, task, target='exception'):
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
    return {**{k: v for k, v in row.items() if k not in ('ECI_old', 'CCR')}, 'diagnostic_status': 'ok', 'probe_layer': task['layer']+1,
            'probe_confidence': confidence, 'gold_confidence': gold_confidence,
            'probe_unseen_predicted': predicted not in task['probes'][NODES[0]].classes_,
            'probe_unseen_gold': gold not in task['probes'][NODES[0]].classes_,
            'observed_labels': task.get('observed_labels', list(task['probes'][NODES[0]].classes_)),
            'missing_labels': task.get('missing_labels', []),
            'baseline_probability': baseline, 'bottleneck': slot, 'slot_jumps': jumps,
            'bottleneck_fallback': fallback}


def oof_diagnose(rows, vectors, folds, seed=42, validation_fraction=.25,
                 prior_rows=None, target='exception'):
    """Outer GroupKFold; every layer selection and fit stays inside its train fold."""
    if folds < 2: raise ValueError('oof-folds must be at least 2')
    rows = with_case_ids(rows)
    out = [None] * len(rows)
    for task in sorted({r['task'] for r in rows}):
        indices = np.array([i for i, r in enumerate(rows) if r['task'] == task])
        groups = [question_id(rows[i]) for i in indices]
        if len(set(groups)) < folds:
            raise ValueError(f'{task}: oof-folds={folds} exceeds {len(set(groups))} question groups')
        for fold, (train, valid) in enumerate(GroupKFold(n_splits=folds).split(indices, groups=groups)):
            training = [rows[i] for i in indices[train]]
            validation_ids = {question_id(rows[i]) for i in indices[valid]}
            assert not validation_ids & {question_id(r) for r in training}
            try:
                bundle = fit_probes(training, [vectors[i] for i in indices[train]], seed,
                                    validation_fraction, prior_rows)
            except ValueError as error:
                raise ValueError(f'{task}: OOF fold {fold}: {error}') from error
            probe = bundle['tasks'][task]
            for i in indices[valid]:
                row = rows[i]
                out[i] = {**diagnose_row(row, vectors[i], probe, target),
                          'oof_fold': fold}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model'); p.add_argument('--adapter'); p.add_argument('--device', default='cpu')
    p.add_argument('--checkpoint')
    p.add_argument('--rollouts', required=True); p.add_argument('--output', required=True)
    p.add_argument('--fit-probe'); p.add_argument('--probe'); p.add_argument('--oof-folds', type=int)
    p.add_argument('--prior-data', help='Training questions for long-tail class priors; otherwise uniform')
    p.add_argument('--seed', type=int, default=42); p.add_argument('--validation-fraction', type=float, default=.25)
    p.add_argument('--target-slot', choices=SLOTS, default='exception')
    p.add_argument('--ccr-endpoint-legacy', action='store_true', help='Optional historical full-vocabulary endpoint contrast')
    a = p.parse_args()
    if a.oof_folds is not None:
        if a.oof_folds < 2 or a.probe: p.error('OOF requires K >= 2 and cannot use --probe')
    elif bool(a.fit_probe) == bool(a.probe):
        p.error('Specify exactly one of --fit-probe or --probe, or use --oof-folds')
    model_path, adapter_path, _, _, _ = checkpoint_source(a.checkpoint, a.model, a.adapter)
    if model_path is None:
        p.error('Specify --model or --checkpoint')
    rows = with_case_ids(read_jsonl(a.rollouts))
    if not rows:
        p.error('Probe data is empty')
    bundle = None
    if a.probe:
        with open(a.probe, 'rb') as f: bundle = pickle.load(f)
        if bundle.get('version') != PROBE_VERSION: p.error('Refit probes for the current question/case grouping protocol')
        if set(bundle['fit_ids']) & {key for r in rows for key in question_keys(r)}: p.error('Probe fitting/evaluation question IDs overlap')
        if (bundle['model'], bundle['adapter']) != (model_path, adapter_path): p.error('Probe/model checkpoint mismatch')
    priors = read_jsonl(a.prior_data) if a.prior_data else None
    if priors is not None:
        target_split = rows[0].get('split', 'probe' if a.fit_probe or a.oof_folds else 'test')
        validate_disjoint({'priors': [{**row, 'split': 'priors'} for row in priors], target_split: rows})
    model, tok = load_model(model_path, adapter_path, device=a.device)
    if a.ccr_endpoint_legacy and model.config.model_type not in ('llama', 'qwen3'):
        p.error('The historical endpoint contrast requires eager full attention')
    vectors, valid_rows, valid_indices = [], [], []
    out = [None] * len(rows)
    for index, row in enumerate(tqdm(rows)):
        if a.ccr_endpoint_legacy:
            try:
                value = ccr_endpoint_legacy(model, tok, prompt(row, tok), row['completion'])
            except ValueError:
                value = None
            row = {**row, 'ccr_endpoint_legacy': value}
        try:
            nodes = node_prefixes(prompt(row, tok), row['completion'])
            if row.get('prediction') not in row['labels']: raise ValueError('Invalid prediction')
        except ValueError as error:
            out[index] = {**row, 'diagnostic_status': str(error)}
            if a.oof_folds is not None: out[index]['oof_fold'] = None
            continue
        vectors.append({n: hidden(model, tok, text) for n, text in nodes.items()})
        valid_rows.append(row); valid_indices.append(index)
    if a.oof_folds is not None:
        try:
            diagnosed = oof_diagnose(valid_rows, vectors, a.oof_folds, a.seed, a.validation_fraction, priors, a.target_slot)
        except ValueError as error: p.error(str(error))
        for index, row in zip(valid_indices, diagnosed): out[index] = row
    elif a.probe:
        for index, row, vec in zip(valid_indices, valid_rows, vectors):
            task = bundle['tasks'].get(row['task'])
            if task is None or task['labels'] != row['labels']:
                out[index] = {**row, 'diagnostic_status': 'missing_or_incompatible_task_probe'}
                continue
            out[index] = diagnose_row(row, vec, task, a.target_slot)
    if a.fit_probe:
        try:
            bundle = fit_probes(valid_rows, vectors, a.seed, a.validation_fraction, priors)
        except ValueError as error: p.error(str(error))
        bundle['model'] = model_path; bundle['adapter'] = adapter_path
        Path(a.fit_probe).parent.mkdir(parents=True, exist_ok=True)
        with open(a.fit_probe, 'wb') as f: pickle.dump(bundle, f)
    write_jsonl(a.output, [r for r in out if r is not None])


if __name__ == '__main__': main()

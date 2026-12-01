"""Offline stage-two interventions. All output rows are forbidden as RL input."""
import argparse
import re
from tqdm import tqdm
from .common import *
from .mechanism import flip_response


def intervene_row(model, tok, row, slot, tau=1., max_new_tokens=256, unknown_target='skip'):
    stale = ('C', 'E', 'Q', 'd', 'score_before', 'score_after', 'norm_score_before', 'norm_score_after',
             'flipped_completion', 'flipped_prediction')
    record = {k: v for k, v in row.items() if k not in stale}
    record.update(offline_intervention=True, intervention_slot=slot, original_slot_state=None,
                  flipped_slot_state=None, flipped_slot_reason=None)
    if not slot: return {**record, 'intervention_status': 'missing_slot'}
    state = parse(row['completion'], row['labels'])[0].get(slot)
    record['original_slot_state'] = state
    pfx = prompt(row, tok)
    flipped = flip_prefix(pfx, row['completion'], slot, unknown_target=unknown_target)
    if flipped is None: return {**record, 'intervention_status': 'not_flippable'}
    record['flipped_slot_state'] = unknown_target if state == 'unknown' else ('no' if state == 'yes' else 'yes')
    altered = flipped[len(pfx):] + generate(model, tok, flipped, max_new_tokens=max_new_tokens, temperature=0)[0]
    reason = re.search(rf'{slot_pattern(slot)}\s*(?:yes|no|unknown)\s*[:：](.*?)(?={ANY_SLOT.pattern}|$)', altered, re.I | re.S)
    record['flipped_slot_reason'] = reason.group(1).strip() if reason else None
    _, prediction = parse(row['completion'], row['labels'])
    _, flipped_prediction = parse(altered, row['labels'])
    record.update(flipped_completion=altered, flipped_prediction=flipped_prediction)
    if prediction is None or flipped_prediction is None:
        return {**record, 'intervention_status': 'invalid_final'}
    gold = row['labels'].index(row['answer'])
    original = label_logprobs(model, tok, final_prefix(pfx, row['completion']), row['labels'], normalize=False)
    changed = label_logprobs(model, tok, final_prefix(pfx, altered), row['labels'], normalize=False)
    before, after = float(original[gold].cpu()), float(changed[gold].cpu())
    return {**record, 'intervention_status': 'ok', 'score_before': before, 'score_after': after,
            'norm_score_before': float(original.log_softmax(0)[gold].cpu()),
            'norm_score_after': float(changed.log_softmax(0)[gold].cpu()),
            **flip_response(before, after, prediction, flipped_prediction, row['answer'], tau)}


def verified_flip(model, tok, row, tau, max_new_tokens):
    annotation = row['flip_annotation']
    slot, kind = annotation['slot'], annotation['kind']
    if slot not in SLOTS or kind not in ('harmful', 'corrective', 'control') or not annotation['source']:
        raise ValueError(f"{row['id']}: a reviewed slot, flip kind and annotation source are required")
    completion = row['completion']
    end = structured_slots(completion)[slot]
    start = re.search(rf'{slot_pattern(slot)}', completion, re.I).start()
    original, altered = annotation['original'], annotation['altered']
    if completion[start:end] != original:
        raise ValueError(f"{row['id']}: original annotation differs from the observed slot")
    states = []
    for text in (original, altered):
        match = re.fullmatch(rf'{slot_pattern(slot)}\s*(yes|no|unknown)\s*[:：](.*)', text, re.I | re.S)
        if not match or not match[2].strip() or ANY_SLOT.search(match[2]):
            raise ValueError(f"{row['id']}: expected exactly one complete annotated slot")
        states.append(match[1].lower())
    if (states[0] == states[1]) != (kind == 'control'):
        raise ValueError(f"{row['id']}: control must preserve the slot state and flips must change it")

    pfx = prompt(row, tok)
    common = completion[:start]
    continuations = [common + text + generate(model, tok, pfx + common + text,
                       max_new_tokens=max_new_tokens, temperature=0)[0] for text in (original, altered)]
    prediction, flipped_prediction = [parse(c, row['labels'])[1] for c in continuations]
    record = {**row, 'offline_intervention': True, 'intervention_slot': slot, 'tau_flip': tau,
              'original_completion': continuations[0], 'flipped_completion': continuations[1],
              'original_prediction': prediction, 'flipped_prediction': flipped_prediction,
              'intervention_status': 'invalid_final', 's0': None, 'sf': None,
              'd': None, 'C': None, 'E': None, 'Q': None}
    if prediction is None or flipped_prediction is None:
        return record
    s0, sf = [float(label_logprobs(model, tok, final_prefix(pfx, c), [row['answer']], normalize=False)[0])
              for c in continuations]
    response = flip_response(s0, sf, prediction, flipped_prediction, row['answer'], tau)
    if kind != 'harmful' or prediction != row['answer']:
        response['C'] = None
    if kind != 'corrective' or prediction == row['answer']:
        response['E'] = None
    return {**record, **response, 'intervention_status': 'ok', 's0': s0, 'sf': sf}


def intervention_rows(items, model, tok, a):
    for row in tqdm(items):
        if a.verified:
            yield {**verified_flip(model, tok, row, a.tau, a.max_new_tokens),
                   'checkpoint': a.adapter or a.model}
            continue
        slot = a.slot or row.get('bottleneck')
        if a.discovery_only and row.get('group') != 'discovery':
            yield {**row, 'offline_intervention': True, 'intervention_status': 'not_discovery',
                   'intervention_slot': slot, 'original_slot_state': parse(row['completion'], row['labels'])[0].get(slot),
                   'flipped_slot_state': None, 'flipped_slot_reason': None}
            continue
        yield intervene_row(model, tok, row, slot, a.tau, a.max_new_tokens, a.flip_unknown)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--adapter')
    p.add_argument('--device', default='cpu'); p.add_argument('--data', required=True); p.add_argument('--output', required=True)
    p.add_argument('--slot', choices=SLOTS); p.add_argument('--tau', type=float, default=1.)
    p.add_argument('--flip-unknown', choices=['skip', 'yes', 'no'], default='skip')
    p.add_argument('--discovery-only', action='store_true', help='Optional subset; boundary study should include all quadrants')
    p.add_argument('--verified', action='store_true', help='Use reviewed flip_annotation slots and regenerate both arms')
    p.add_argument('--resume', action='store_true', help='Append missing questions to an existing intervention output')
    p.add_argument('--max-new-tokens', type=int, default=256); p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.tau <= 0: p.error('tau must be positive')
    items = read_jsonl(a.data)
    settings = dict(model=a.model, adapter=a.adapter, slot=a.slot, tau=a.tau, seed=a.seed,
                    max_new_tokens=a.max_new_tokens, flip_unknown=a.flip_unknown,
                    discovery_only=a.discovery_only, verified=a.verified)
    if a.resume:
        fields = ['id', 'task', 'text', 'labels', 'answer', 'completion']
        if a.verified:
            fields.append('flip_annotation')
        elif a.slot is None:
            fields.append('bottleneck')
        if not a.verified and a.discovery_only:
            fields.append('group')
        saved = saved_jsonl_prefix(a.output, items, fields, {'intervention_run': settings})
        items = items[len(saved):]
        print(f'{a.output}: {len(saved)} saved questions, {len(items)} remaining', flush=True)
        if not items and Path(a.output).is_file():
            return
    seed_all(a.seed)
    model, tok = load_model(a.model, a.adapter, device=a.device)
    rows = ({**row, 'intervention_run': settings} for row in intervention_rows(items, model, tok, a))
    write_jsonl(a.output, rows, append=a.resume, line_buffered=True)


if __name__ == '__main__': main()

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
    reason = re.search(rf'\[{slot}\]\s*(?:yes|no|unknown)\s*[:：](.*?)(?=\[(?:facts|rule|exception|final)\]|$)', altered, re.I | re.S)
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


def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--adapter')
    p.add_argument('--device', default='cpu'); p.add_argument('--data', required=True); p.add_argument('--output', required=True)
    p.add_argument('--slot', choices=SLOTS); p.add_argument('--tau', type=float, default=1.)
    p.add_argument('--flip-unknown', choices=['skip', 'yes', 'no'], default='skip')
    p.add_argument('--discovery-only', action='store_true', help='Optional subset; boundary study should include all quadrants')
    p.add_argument('--max-new-tokens', type=int, default=256); p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.tau <= 0: p.error('tau must be positive')
    seed_all(a.seed); model, tok = load_model(a.model, a.adapter, device=a.device); out = []
    for row in tqdm(read_jsonl(a.data)):
        slot = a.slot or row.get('bottleneck')
        if a.discovery_only and row.get('group') != 'discovery':
            out.append({**row, 'offline_intervention': True, 'intervention_status': 'not_discovery',
                        'intervention_slot': slot, 'original_slot_state': parse(row['completion'], row['labels'])[0].get(slot),
                        'flipped_slot_state': None, 'flipped_slot_reason': None})
            continue
        out.append(intervene_row(model, tok, row, slot, a.tau, a.max_new_tokens, a.flip_unknown))
    write_jsonl(a.output, out)


if __name__ == '__main__': main()

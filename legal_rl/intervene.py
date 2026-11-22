"""Offline stage-two intervention. Generated counterfactuals never become RL seeds."""
import argparse
import re
from tqdm import tqdm
from .common import *
from .mechanism import flip_response


def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--adapter')
    p.add_argument('--device', default='cpu'); p.add_argument('--data', required=True); p.add_argument('--output', required=True)
    p.add_argument('--slot', choices=SLOTS); p.add_argument('--tau', type=float, default=1.)
    p.add_argument('--discovery-only', action='store_true', help='Optional subset; boundary study should include all quadrants')
    p.add_argument('--max-new-tokens', type=int, default=256); p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.tau <= 0: p.error('tau must be positive')
    seed_all(a.seed); model, tok = load_model(a.model, a.adapter, device=a.device); out = []
    for row in tqdm(read_jsonl(a.data)):
        # Clear stale measurements if rerunning a different slot.
        row = {k: v for k, v in row.items() if k not in ('C', 'E', 'Q', 'd')}
        if a.discovery_only and row.get('group') != 'discovery':
            out.append({**row, 'intervention_status': 'not_discovery'}); continue
        slot = a.slot or row.get('bottleneck')
        if not slot:
            out.append({**row, 'intervention_status': 'missing_slot'}); continue
        pfx = prompt(row, tok); flipped = flip_prefix(pfx, row['completion'], slot)
        if flipped is None:
            out.append({**row, 'intervention_status': 'not_flippable', 'intervention_slot': slot}); continue
        # Baseline is the original trajectory, as specified by s^0 and r_j.
        altered = flipped[len(pfx):] + generate(model, tok, flipped, max_new_tokens=a.max_new_tokens, temperature=0)[0]
        _, prediction = parse(row['completion'], row['labels'])
        _, flipped_prediction = parse(altered, row['labels'])
        record = {**row, 'intervention_slot': slot, 'flipped_completion': altered, 'flipped_prediction': flipped_prediction,
                  'offline_intervention': True}
        if prediction is None or flipped_prediction is None:
            out.append({**record, 'intervention_status': 'invalid_final'}); continue
        with torch.no_grad():
            gold = row['labels'].index(row['answer'])
            original = float(label_logprobs(model, tok, final_prefix(pfx, row['completion']), row['labels'], normalize=False)[gold].cpu())
            changed = float(label_logprobs(model, tok, final_prefix(pfx, altered), row['labels'], normalize=False)[gold].cpu())
        out.append({**record, 'intervention_status': 'ok', 'score_before': original, 'score_after': changed,
                    **flip_response(original, changed, prediction, flipped_prediction, row['answer'], a.tau)})
    write_jsonl(a.output, out)


if __name__ == '__main__': main()

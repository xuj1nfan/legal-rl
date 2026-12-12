"""Offline stage-two interventions. All output rows are forbidden as RL input."""
import argparse
import math
import re
from tqdm import tqdm
from .common import *
from .mechanism import flip_response


PAIRED_CEQ_PROTOCOL = 'frozen_original_narrow_prefix_tokens_v2'
DEFAULT_MAX_TOK_DIFF = 3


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


def validate_verified_annotation(row):
    annotation = row['flip_annotation']
    slot, kind = annotation['slot'], annotation['kind']
    source = annotation.get('source')
    if slot not in SLOTS or kind not in ('harmful', 'corrective', 'control') or not isinstance(source, str) or not source.strip():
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
    return start, states


def verified_flip(model, tok, row, tau, max_new_tokens, require_structured=False):
    start, states = validate_verified_annotation(row)
    annotation = row['flip_annotation']
    slot, kind = annotation['slot'], annotation['kind']
    pfx = prompt(row, tok)
    common = row['completion'][:start]
    continuations = [common + text + generate(model, tok, pfx + common + text,
                       max_new_tokens=max_new_tokens, temperature=0)[0]
                     for text in (annotation['original'], annotation['altered'])]
    prediction, flipped_prediction = [parse(c, row['labels'])[1] for c in continuations]
    original_structured, altered_structured = map(validate_structure, continuations)
    record = {**row, 'offline_intervention': True, 'intervention_slot': slot, 'tau_flip': tau,
              'original_slot_state': states[0], 'flipped_slot_state': states[1],
              'original_completion': continuations[0], 'flipped_completion': continuations[1],
              'original_prediction': prediction, 'flipped_prediction': flipped_prediction,
              'original_structure_valid': original_structured, 'flipped_structure_valid': altered_structured,
              'intervention_status': 'invalid_final', 's0': None, 'sf': None,
              'd': None, 'C': None, 'E': None, 'Q': None}
    if prediction is None or flipped_prediction is None:
        return record
    if require_structured and not (original_structured and altered_structured):
        return {**record, 'intervention_status': 'invalid_structure'}
    s0, sf = [float(label_logprobs(model, tok, final_prefix(pfx, c), [row['answer']], normalize=False)[0])
              for c in continuations]
    response = flip_response(s0, sf, prediction, flipped_prediction, row['answer'], tau)
    if kind != 'harmful' or prediction != row['answer']:
        response['C'] = None
    if kind != 'corrective' or prediction == row['answer']:
        response['E'] = None
    return {**record, **response, 'intervention_status': 'ok', 's0': s0, 'sf': sf}


def paired_ceq_inputs(row, tok):
    flip, control = row['flip_annotation'], row['control_annotation']
    start, states = validate_verified_annotation(row)
    validate_verified_annotation({**row, 'flip_annotation': control})
    _, prediction = parse(row['completion'], row['labels'])
    expected_kind = 'harmful' if prediction == row['answer'] else 'corrective'
    if (prediction is None or row['prediction'] != prediction or flip['kind'] != expected_kind
            or control['kind'] != 'control' or control['slot'] != flip['slot']):
        raise ValueError(f"{row['id']}: expected a reviewed polarity-matched flip and control on the same slot")
    rendered = prompt(row, tok)
    common = row['completion'][:start]
    prefixes = dict(original=common + flip['original'], flip=common + flip['altered'],
                    control=common + control['altered'])
    lengths = {arm: len(tok.encode(rendered + prefix, add_special_tokens=False))
               for arm, prefix in prefixes.items()}
    return rendered, prefixes, lengths, states


def ceq_length_metrics(lengths):
    return dict(tok_orig=lengths['original'], tok_flip=lengths['flip'], tok_ctrl=lengths['control'],
                delta_flip=lengths['flip'] - lengths['original'],
                delta_ctrl=lengths['control'] - lengths['original'])


def ceq_length_span(lengths):
    return max(lengths.values()) - min(lengths.values())


def paired_ceq_row(model, tok, row, tau, max_new_tokens, max_tok_diff=DEFAULT_MAX_TOK_DIFF):
    rendered, prefixes, lengths, states = paired_ceq_inputs(row, tok)
    if max_tok_diff < 0 or ceq_length_span(lengths) > max_tok_diff:
        raise ValueError(f"{row['id']}: intervention prefix token span exceeds {max_tok_diff} ({lengths})")
    length_metrics = ceq_length_metrics(lengths)
    if row.get('tok_orig', lengths['original']) != lengths['original']:
        raise ValueError(f"{row['id']}: original prefix token count changed since preparation")
    original = row['completion']
    completions = {'original': original}
    for arm in ('flip', 'control'):
        prefix = prefixes[arm]
        completions[arm] = prefix + generate(model, tok, rendered + prefix,
                                             max_new_tokens=max_new_tokens, temperature=0)[0]
    predictions = {arm: parse(text, row['labels'])[1] for arm, text in completions.items()}
    statuses = {}
    scores = {}
    for arm, text in completions.items():
        if predictions[arm] is None:
            statuses[arm] = 'invalid_final'
            scores[arm] = None
        elif not validate_structure(text):
            statuses[arm] = 'invalid_structure'
            scores[arm] = None
        else:
            score = float(label_logprobs(model, tok, final_prefix(rendered, text),
                                         [row['answer']], normalize=False)[0])
            statuses[arm] = 'ok' if math.isfinite(score) else 'invalid_score'
            scores[arm] = score if math.isfinite(score) else None
    paired_valid = all(status == 'ok' for status in statuses.values())
    metrics = dict(d=None, C=None, E=None, Q=None, Q_ctrl=None, Q_net=None)
    if paired_valid:
        metrics.update(flip_response(scores['original'], scores['flip'], predictions['original'],
                                     predictions['flip'], row['answer'], tau))
        metrics['E' if predictions['original'] == row['answer'] else 'C'] = None
        metrics['Q_ctrl'] = float(predictions['control'] != predictions['original'])
        metrics['Q_net'] = metrics['Q'] - metrics['Q_ctrl']
    return {**row, **metrics, **length_metrics, 'offline_intervention': True, 'protocol': PAIRED_CEQ_PROTOCOL,
            'intervention_slot': row['flip_annotation']['slot'], 'tau_flip': tau,
            'original_slot_state': states[0], 'flipped_slot_state': states[1],
            'prefix_token_counts': lengths, 'arm_statuses': statuses,
            'intervention_status': 'ok' if paired_valid else 'invalid_triplet',
            'original_completion': original, 'original_prediction': predictions['original'],
            'flipped_completion': completions['flip'], 'flipped_prediction': predictions['flip'],
            'control_completion': completions['control'], 'control_prediction': predictions['control'],
            's0': scores['original'], 'sf': scores['flip'], 'sctrl': scores['control']}


def intervention_rows(items, model, tok, a):
    for row in tqdm(items):
        if a.paired_ceq:
            yield {**paired_ceq_row(model, tok, row, a.tau, a.max_new_tokens, a.max_tok_diff),
                   'checkpoint': a.adapter or a.model}
            continue
        if a.verified:
            yield {**verified_flip(model, tok, row, a.tau, a.max_new_tokens, a.require_structured),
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
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--verified', action='store_true', help='Use reviewed flip_annotation slots and regenerate both arms')
    mode.add_argument('--paired-ceq', action='store_true', help='Use the saved original and two reviewed length-matched edits')
    p.add_argument('--max-tok-diff', type=int, default=DEFAULT_MAX_TOK_DIFF,
                   help='Maximum Token span across the three paired intervention prefixes')
    p.add_argument('--require-structured', action='store_true', help='Only score verified pairs with two complete structured trajectories')
    p.add_argument('--resume', action='store_true', help='Append missing questions to an existing intervention output')
    p.add_argument('--max-new-tokens', type=int, default=256); p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if not math.isfinite(a.tau) or a.tau <= 0 or a.max_new_tokens < 1:
        p.error('tau must be finite and positive, and max-new-tokens must be positive')
    if a.max_tok_diff < 0:
        p.error('max-tok-diff must be nonnegative')
    if a.require_structured and not a.verified:
        p.error('--require-structured requires --verified')
    items = read_jsonl(a.data)
    settings = dict(model=a.model, adapter=a.adapter, slot=a.slot, tau=a.tau, seed=a.seed,
                    max_new_tokens=a.max_new_tokens, flip_unknown=a.flip_unknown,
                    discovery_only=a.discovery_only, verified=a.verified)
    if a.require_structured:
        settings['require_structured'] = True
    if a.paired_ceq:
        settings['paired_ceq_protocol'] = PAIRED_CEQ_PROTOCOL
        settings['max_tok_diff'] = a.max_tok_diff
    if a.resume:
        fields = ['id', 'task', 'text', 'labels', 'answer', 'completion']
        if a.paired_ceq:
            fields.extend(('candidate_id', 'prediction', 'flip_annotation', 'control_annotation'))
        elif a.verified:
            fields.append('flip_annotation')
        elif a.slot is None:
            fields.append('bottleneck')
        if not (a.verified or a.paired_ceq) and a.discovery_only:
            fields.append('group')
        saved = saved_jsonl_prefix(a.output, items, fields, {'intervention_run': settings})
        items = items[len(saved):]
        print(f'{a.output}: {len(saved)} saved questions, {len(items)} remaining', flush=True)
        if not items and Path(a.output).is_file():
            return
    if a.verified:
        for row in items:
            validate_verified_annotation(row)
    seed_all(a.seed)
    model, tok = load_model(a.model, a.adapter, device=a.device)
    rows = ({**row, 'intervention_run': settings} for row in intervention_rows(items, model, tok, a))
    write_jsonl(a.output, rows, append=a.resume, line_buffered=True)


if __name__ == '__main__': main()

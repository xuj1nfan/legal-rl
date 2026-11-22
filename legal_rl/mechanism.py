"""Plan-defined metrics and scheduling. No model, gradient or flip features here."""
import math
import re

SLOTS = ('facts', 'rule', 'exception')
GROUPS = ('discovery', 'formal_justification', 'justification', 'bypass')
METHODS = ('standard', 'learnalign', 'gating', 'branch', 'map')
DEFAULT_WEIGHTS = dict(zip(GROUPS, (1.0, 0.7, 0.1, 0.0)))


def early_commitment(p0, pt, baseline, epsilon=0.1):
    if epsilon <= 0 or not all(0 <= p <= 1 for p in (p0, pt, baseline)):
        raise ValueError('Invalid ECI probabilities or epsilon')
    return min(1.0, max(0.0, (p0-baseline)) / max(pt-baseline, epsilon))


def quadrant(eci, ccr, eci_threshold=0.8, ccr_threshold=0.01):
    if eci is None or ccr is None or not math.isfinite(eci) or not math.isfinite(ccr):
        return None
    if eci < eci_threshold:
        return 'discovery' if ccr >= ccr_threshold else 'bypass'
    return 'formal_justification' if ccr >= ccr_threshold else 'justification'


def pivotal_slot(gold_confidence, target='exception', threshold=0.05):
    if target not in SLOTS:
        raise ValueError('Invalid fallback target slot')
    values = [gold_confidence[n] for n in ('start',) + SLOTS]
    jumps = {s: abs(values[i+1]-values[i]) for i, s in enumerate(SLOTS)}
    slot = max(jumps, key=jumps.get)
    fallback = jumps[slot] < threshold
    return (target if fallback else slot), jumps, fallback


def branch_prefix(completion, slot):
    """Keep only completed seed slots; regenerate the entire pivotal slot."""
    if slot not in SLOTS:
        raise ValueError('Invalid pivotal slot')
    match = re.search(rf'\[{slot}\]', completion, re.I)
    if match is None:
        raise ValueError(f'Missing slot {slot}')
    prefix = completion[:match.start()]
    if re.search(r'\[final\]', prefix, re.I):
        raise ValueError('Answer leakage in prefix')
    for previous in SLOTS[:SLOTS.index(slot)]:
        if not re.search(rf'\[{previous}\]\s*(yes|no|unknown)\s*[:：]', prefix, re.I):
            raise ValueError('Incomplete seed prefix')
    return prefix + f'[{slot}]'


def flip_response(score_before, score_after, prediction, flipped_prediction, answer, tau=1.0):
    if tau <= 0:
        raise ValueError('tau must be positive')
    d = math.tanh((score_before-score_after)/tau)
    correct = prediction == answer
    return dict(d=d, C=max(d, 0.0) if correct else 0.0,
                E=max(-d, 0.0) if not correct else 0.0,
                Q=float(prediction != flipped_prediction))


def sampling_weight(row, method, weights=None):
    if method in ('gating', 'map'):
        return (weights or DEFAULT_WEIGHTS).get(row.get('group'), 0.0)
    if method == 'learnalign':
        if 'U' not in row or 'alignment' not in row or row['U'] is None:
            raise ValueError('LearnAlign requires U and alignment fields, with non-null U')
        if row['alignment'] is None: return 0.0
        return max(0.0, row['U'] + row['alignment'])
    if method == 'branch' and row.get('diagnostic_status') != 'ok': return 0.0
    return 1.0


def fixed_prefix(row, method):
    use_branch = method == 'branch' or (method == 'map' and row.get('group') == 'discovery')
    if not use_branch:
        return ''
    if row.get('diagnostic_status') != 'ok':
        raise ValueError('Branching requires a valid seed diagnostic')
    return branch_prefix(row['completion'], row['bottleneck'])
